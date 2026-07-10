"""Verbatim ports from the validated TRELLIS.2 research script
(trellis2-vram-test/modal_vram_test_t2.py, reviewed 2026-07-07):

  _patch_trellis2()    — the 3 required runtime patches, applied
                         programmatically at backend load (checked-in patch
                         step, never manual edits)
  _add_multi_image()   — multi-view via inference-time sampler injection,
                         with all 7 documented bug fixes baked in

Only deviation from the Modal original: the TRELLIS.2 checkout root is
parameterized (env AIWORKER_TRELLIS2_ROOT, default ~/aiworker/trellis2)
instead of the container's hardcoded /opt/trellis2.
"""
import os
from pathlib import Path


def trellis2_root() -> Path:
    return Path(os.environ.get("AIWORKER_TRELLIS2_ROOT",
                               Path.home() / "aiworker" / "trellis2"))


def _patch_trellis2(model_dir):
    """Apply 3 required runtime patches before importing trellis2."""
    import json

    root = trellis2_root()

    # Patch 1: DINOv3ViTModel attribute path — transformers 5.x nests the encoder
    # as model.model, so layers are at model.model.layer, not model.layer.
    _ife = str(root / "trellis2" / "modules" / "image_feature_extractor.py")
    with open(_ife) as f:
        src = f.read()
    patched = src.replace(
        "for i, layer_module in enumerate(self.model.layer):",
        "for i, layer_module in enumerate(self.model.model.layer):  # ponytail: encoder nested under .model in transformers 5.x",
    )
    if patched != src:
        with open(_ife, "w") as f:
            f.write(patched)
        print("[patch] DINOv3 attribute path fixed")

    # Patch 2: BiRefNet stub — briaai/RMBG-2.0 is gated (403); pipeline loads it
    # eagerly at init even when preprocess_image=False. We use rembg instead.
    with open(str(root / "trellis2" / "pipelines" / "rembg" / "BiRefNet.py"), "w") as f:
        f.write(
            "class BiRefNet:\n"
            "    def __init__(self, **kw): pass  # ponytail: briaai/RMBG-2.0 gated\n"
            "    def to(self, device): return self\n"
            "    def __call__(self, image): raise RuntimeError('BiRefNet stub')\n"
        )

    # Patch 3: Restore DINOv3 model name if a previous run wrote dinov2.
    actual_cfg = os.path.realpath(os.path.join(model_dir, "pipeline.json"))
    with open(actual_cfg) as f:
        cfg = json.load(f)
    try:
        img_args = cfg["args"]["image_cond_model"]["args"]
        if "dinov2" in img_args.get("model_name", ""):
            img_args["model_name"] = "facebook/dinov3-vitl16-pretrain-lvd1689m"
            with open(actual_cfg, "w") as f:
                json.dump(cfg, f)
            print("[patch] Restored DINOv3 model name in pipeline.json")
    except (KeyError, TypeError):
        pass


def _add_multi_image(pipeline_class):
    """Multi-view via inference-time sampler injection. Ported from TRELLIS v1.

    The patch slices `cond` to one view and passes everything else (neg_cond,
    guidance_strength, guidance_rescale, ...) straight through — so it doesn't
    care how v1 vs v2 name their CFG params. _inference_model is the CFG-combining
    method in both versions; we wrap it, not the raw model call.
    """
    import torch
    from contextlib import contextmanager

    @contextmanager
    def inject_sampler_multi_image(self, sampler_name, num_images, mode='stochastic'):
        sampler = getattr(self, sampler_name)
        old = sampler._inference_model          # bound CFG method
        sampler._old_inference_model = old

        if mode == 'stochastic':                # one view per step, rotating — same cost as single-image
            step = [0]
            logged = [False]
            def _new(inst, model, x_t, t, cond, **kwargs):
                i = step[0] % num_images
                step[0] += 1
                if not logged[0]:  # Test 3: confirm cond has N views, not 1
                    print(f"[inject] {sampler_name} cond {cond.shape} → view {cond[i:i+1].shape}")
                    logged[0] = True
                return old(model, x_t, t, cond=cond[i:i+1], **kwargs)
        elif mode == 'multidiffusion':          # all views every step, averaged — N× cost
            def _new(inst, model, x_t, t, cond, **kwargs):
                preds = [old(model, x_t, t, cond=cond[i:i+1], **kwargs)
                         for i in range(cond.shape[0])]
                return sum(preds) / len(preds)
        else:
            raise ValueError(mode)

        sampler._inference_model = _new.__get__(sampler, type(sampler))
        try:
            yield
        finally:
            sampler._inference_model = old
            delattr(sampler, '_old_inference_model')

    @torch.no_grad()
    def run_multi_image(
        self, images, pipeline_type=None, seed=42,
        ss_mode='stochastic',          # IMPORTANT: stochastic, NOT multidiffusion — multidiffusion averages occupancy and collapses vertex count
        slat_mode='stochastic',        # per-voxel refine; rotating views is fine + fast
        sparse_structure_sampler_params=None, shape_slat_sampler_params=None,
        tex_slat_sampler_params=None, preprocess_image=True,
        include_texture=False, max_num_tokens=49152,
    ):
        pipeline_type = pipeline_type or self.default_pipeline_type
        N = len(images)
        if N < 1:
            raise ValueError("run_multi_image requires at least one image")
        sparse_structure_sampler_params = sparse_structure_sampler_params or {}
        shape_slat_sampler_params = shape_slat_sampler_params or {}
        tex_slat_sampler_params = tex_slat_sampler_params or {}
        if preprocess_image:
            images = [self.preprocess_image(img) for img in images]
        torch.manual_seed(seed)

        cond_512 = self.get_cond(images, 512)
        cond_512['neg_cond'] = cond_512['neg_cond'][:1]
        cond_1024 = None
        if pipeline_type != '512':
            cond_1024 = self.get_cond(images, 1024)
            cond_1024['neg_cond'] = cond_1024['neg_cond'][:1]

        ss_res = {'512': 32, '1024': 64, '1024_cascade': 32, '1536_cascade': 32}[pipeline_type]

        # Inject sparse-structure sampler with all N views. Do NOT mean-pool features —
        # DINOv3 patch tokens are spatially indexed per view; averaging across views is
        # out-of-distribution conditioning → low vertex count. ss_mode must be stochastic:
        # multidiffusion averages the occupancy prediction and collapses the vertex count.
        with self.inject_sampler_multi_image('sparse_structure_sampler', N, ss_mode):
            coords = self.sample_sparse_structure(cond_512, ss_res, 1, sparse_structure_sampler_params)

        with self.inject_sampler_multi_image('shape_slat_sampler', N, slat_mode):
            if pipeline_type == '512':
                shape_slat = self.sample_shape_slat(
                    cond_512, self.models['shape_slat_flow_model_512'], coords, shape_slat_sampler_params)
                res = 512
            elif pipeline_type == '1024':
                shape_slat = self.sample_shape_slat(
                    cond_1024, self.models['shape_slat_flow_model_1024'], coords, shape_slat_sampler_params)
                res = 1024
            else:  # cascade — both internal calls pass their own cond, injection sees the right tensor
                target = 1024 if pipeline_type == '1024_cascade' else 1536
                shape_slat, res = self.sample_shape_slat_cascade(
                    cond_512, cond_1024,
                    self.models['shape_slat_flow_model_512'], self.models['shape_slat_flow_model_1024'],
                    512, target, coords, shape_slat_sampler_params, max_num_tokens)

        # Texture: single view is fine for FDM (discarded at STL export anyway).
        _c = cond_1024 or cond_512
        tex_cond = {'cond': _c['cond'][:1], 'neg_cond': _c['neg_cond']}
        if include_texture:
            with self.inject_sampler_multi_image('tex_slat_sampler', N, slat_mode):
                tex_slat = self.sample_tex_slat(
                    cond_1024, self.models[f'tex_slat_flow_model_{min(res,1024)}'],
                    shape_slat, tex_slat_sampler_params)
        else:
            tex_slat = self.sample_tex_slat(
                tex_cond, self.models[f'tex_slat_flow_model_{min(res,1024)}'],
                shape_slat, tex_slat_sampler_params)

        torch.cuda.empty_cache()
        return self.decode_latent(shape_slat, tex_slat, res)

    pipeline_class.inject_sampler_multi_image = inject_sampler_multi_image
    pipeline_class.run_multi_image = run_multi_image
