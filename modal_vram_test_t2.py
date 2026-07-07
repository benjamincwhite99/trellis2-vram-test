#!/usr/bin/env python3
"""
TRELLIS.2-4B (microsoft/TRELLIS.2-4B) Modal test script.
Supports single-image and multi-image (multi-view) inference.

Key differences from TRELLIS v1:
- O-Voxel architecture replaces spconv — 5 compiled CUDA extensions
- BiRefNet background removal is gated (403); we use rembg instead
- pipeline_type='512' is the lowest-VRAM tier
- Requires low_vram=True (default) on 16 GB; needs ~32 GB system RAM
"""
import pathlib
import modal

hf_cache = modal.Volume.from_name("trellis2-hf-cache", create_if_missing=True)

# Prepended to every compiled-extension install command.
# No GPU in the build container → TORCH_CUDA_ARCH_LIST prevents IndexError
# from _get_cuda_arch_flags returning an empty list.
_CENV = (
    "CXX=g++ "
    "CUDA_HOME=/usr/local/cuda "
    "TORCH_CUDA_ARCH_LIST='7.5;8.0;8.6;8.9;9.0'"
)

image = (
    # CUDA 12.4 devel: gives us nvcc. Modal's pip mirror serves torch compiled
    # for CUDA 13.0; we patch cpp_extension._check_cuda_version to pass instead
    # of raise (nvcc 12.4 is forward-compatible with CUDA 13.0 runtime).
    modal.Image.from_registry(
        "nvcr.io/nvidia/cuda:12.4.1-devel-ubuntu22.04",
        add_python="3.11",
    )
    .apt_install([
        "git", "gcc", "g++", "build-essential", "ninja-build",
        "libgl1-mesa-dev", "libglib2.0-0", "libsm6", "libxrender1", "libxext6",
    ])
    .run_commands(
        # 1. PyTorch (Modal mirror overrides version; always get latest + CUDA 13.0)
        "pip install torch torchvision torchaudio",
        "python3 -c 'import torch; print(f\"[diag] torch={torch.__version__} cuda={torch.version.cuda}\")'",

        # 2. Patch the fatal CUDA version mismatch check to a no-op.
        "TORCH_EXT=$(python3 -c 'import torch, pathlib; "
            "print(pathlib.Path(torch.__file__).parent / \"utils\" / \"cpp_extension.py\")') && "
        "sed -i "
            "'s/raise RuntimeError(CUDA_MISMATCH_MESSAGE, cuda_str_version, torch\\.version\\.cuda)"
            "/pass  # ponytail: nvcc 12.4 forward-compat with cuda 13.0 runtime/g' "
            '"$TORCH_EXT" && '
        "grep -c 'ponytail' \"$TORCH_EXT\" && echo '[diag] CUDA version check patched'",

        # 3. Build tools + xformers (TRELLIS.2 README supports ATTN_BACKEND=xformers,
        #    skipping flash-attn to avoid another compilation battle)
        "pip install packaging ninja wheel xformers",

        # 4. Python runtime deps (TRELLIS.2 setup.sh --basic, minus gradio/tensorboard)
        "pip install "
            "imageio imageio-ffmpeg tqdm easydict opencv-python-headless "
            "trimesh transformers pandas lpips zstandard pillow kornia timm einops "
            "huggingface_hub safetensors accelerate",

        # 5. utils3d — pinned commit from TRELLIS.2's own setup.sh
        "pip install 'git+https://github.com/EasternJournalist/utils3d.git"
            "@9a4eb15e4021b67b12c460c7057d642626897ec8'",

        # 6. nvdiffrast v0.4.0 (TRELLIS.2 setup.sh pins this branch)
        "git clone --depth 1 -b v0.4.0 "
            "https://github.com/NVlabs/nvdiffrast.git /tmp/nvdiffrast && "
        f"{_CENV} pip install --no-build-isolation /tmp/nvdiffrast",
        "python3 -c 'import nvdiffrast; print(\"[diag] nvdiffrast ok\")'",

        # 7. nvdiffrec — JeffreyXiang renderutils fork (PBR texture rendering)
        "git clone --depth 1 -b renderutils "
            "https://github.com/JeffreyXiang/nvdiffrec.git /tmp/nvdiffrec && "
        f"{_CENV} pip install --no-build-isolation /tmp/nvdiffrec",

        # 8. CuMesh — sparse mesh ops used by TRELLIS.2's O-Voxel representations
        "git clone --depth 1 --recurse-submodules "
            "https://github.com/JeffreyXiang/CuMesh.git /tmp/cumesh && "
        f"{_CENV} pip install --no-build-isolation /tmp/cumesh",

        # 9. FlexGEMM — sparse GEMM; o-voxel depends on this, so install before it
        "git clone --depth 1 --recurse-submodules "
            "https://github.com/JeffreyXiang/FlexGEMM.git /tmp/flexgemm && "
        f"{_CENV} pip install --no-build-isolation /tmp/flexgemm",

        # 10. Clone TRELLIS.2 repo (o-voxel lives inside it as a directory)
        "git clone --depth 1 --recurse-submodules "
            "https://github.com/microsoft/TRELLIS.2 /opt/trellis2 && "
            "echo '[diag] TRELLIS.2 cloned'",

        # 11. o-voxel — last because it links against cumesh + flexgemm
        f"{_CENV} pip install --no-build-isolation /opt/trellis2/o-voxel",
        # ponytail: no import-diag for o_voxel/trellis2 here — flex_gemm calls
        # torch.cuda.get_device_name() at module level for triton autotune, which
        # requires a live GPU driver. Build containers have none. Runtime has A100. ✓

        # 12. Register /opt/trellis2 on the Python path (no setup.py at repo root)
        "python3 -c 'import site; "
            "open(site.getsitepackages()[0]+\"/trellis2.pth\",\"w\").write(\"/opt/trellis2\\n\")' && "
            "echo '[diag] trellis2 path registered'",

        # 13. rembg for background removal — pre-download u2net so it's baked into the image
        "pip install 'rembg[cpu]'",
        "python3 -c 'from rembg import new_session; new_session(\"u2net\"); print(\"[diag] rembg u2net cached\")'",
    )
)

app = modal.App("trellis2-vram-test", image=image)


# ---------------------------------------------------------------------------
# Shared helpers (module-level so cloudpickle captures them for both functions)
# ---------------------------------------------------------------------------

def _patch_trellis2(model_dir):
    """Apply 3 required runtime patches before importing trellis2."""
    import json, os

    # Patch 1: DINOv3ViTModel attribute path — transformers 5.x nests the encoder
    # as model.model, so layers are at model.model.layer, not model.layer.
    _ife = "/opt/trellis2/trellis2/modules/image_feature_extractor.py"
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
    with open("/opt/trellis2/trellis2/pipelines/rembg/BiRefNet.py", "w") as f:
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
        sparse_structure_sampler_params={}, shape_slat_sampler_params={},
        tex_slat_sampler_params={}, preprocess_image=True,
        include_texture=False, max_num_tokens=49152,
    ):
        pipeline_type = pipeline_type or self.default_pipeline_type
        N = len(images)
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


# ---------------------------------------------------------------------------
# Modal functions
# ---------------------------------------------------------------------------

@app.function(
    gpu="A10G",
    timeout=3600,
    volumes={"/root/.cache/huggingface": hf_cache},
    secrets=[modal.Secret.from_name("huggingface")],
)
def run_comparison(image_bytes: bytes) -> dict:
    import gc, io, os, time
    import torch
    from PIL import Image as PILImage, ImageOps as PILImageOps
    from rembg import remove as rembg_remove
    from huggingface_hub import snapshot_download
    import o_voxel.postprocess

    os.environ["ATTN_BACKEND"] = "xformers"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    img = PILImageOps.exif_transpose(PILImage.open(io.BytesIO(image_bytes)))
    img = rembg_remove(img.convert("RGBA"))
    print(f"[rembg] background removed, size={img.size}")

    model_dir = snapshot_download("microsoft/TRELLIS.2-4B")
    _patch_trellis2(model_dir)

    from trellis2.pipelines import Trellis2ImageTo3DPipeline

    pipe = Trellis2ImageTo3DPipeline.from_pretrained(model_dir)
    pipe.cuda()
    gpu_name = torch.cuda.get_device_name(0)
    print(f"GPU: {gpu_name}  low_vram={pipe.low_vram}\n")

    results = {}
    for res in ("512", "1024"):
        gc.collect()
        torch.cuda.empty_cache()
        t0 = time.time()
        out = pipe.run(img, pipeline_type=res, preprocess_image=False, seed=42)
        elapsed = time.time() - t0
        mesh = out[0]
        print(f"[{res}] inference: {elapsed:.1f}s  vertices={len(mesh.vertices)}")

        t1 = time.time()
        mesh.simplify(16_777_216)
        glb_scene = o_voxel.postprocess.to_glb(
            vertices=mesh.vertices, faces=mesh.faces, attr_volume=mesh.attrs,
            coords=mesh.coords, attr_layout=mesh.layout, voxel_size=mesh.voxel_size,
            aabb=[[-0.5,-0.5,-0.5],[0.5,0.5,0.5]],
            decimation_target=200_000, texture_size=1024, remesh=True, remesh_band=1, remesh_project=0,
        )
        buf = io.BytesIO()
        glb_scene.export(buf, file_type="glb")
        glb_bytes = buf.getvalue()
        print(f"[{res}] export: {time.time()-t1:.1f}s  GLB size={len(glb_bytes)//1024} KB")
        results[res] = {"elapsed_s": elapsed, "glb": glb_bytes}

    hf_cache.commit()
    return {
        "gpu": gpu_name,
        "elapsed_512": results["512"]["elapsed_s"],
        "elapsed_1024": results["1024"]["elapsed_s"],
        "glb_512": results["512"]["glb"],
        "glb_1024": results["1024"]["glb"],
    }


@app.function(
    gpu="A10G",
    timeout=3600,
    volumes={"/root/.cache/huggingface": hf_cache},
    secrets=[modal.Secret.from_name("huggingface")],
)
def run_multi_image_test(
    images_bytes: list[bytes],
    pipeline_type: str = None,    # None → model's default_pipeline_type (cascade for 4B)
    mode: str = "stochastic",     # slat_mode: 'stochastic' (fast) or 'multidiffusion' (better cross-view fusion, N× slat cost)
    ss_steps: int = None,         # sparse-structure diffusion steps (None = model default ~12)
    slat_steps: int = None,       # shape-slat diffusion steps (None = default; 50 sharpens detail)
    decimation_target: int = 200_000,  # exported GLB face budget. 200K = print-grade; raise for visual eval
) -> dict:
    import io, os, time
    import torch
    from PIL import Image as PILImage, ImageOps as PILImageOps
    from rembg import remove as rembg_remove
    from huggingface_hub import snapshot_download
    import o_voxel.postprocess

    os.environ["ATTN_BACKEND"] = "xformers"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    def _prep(b):
        # rembg → RGBA. Pipeline's preprocess_image then crops/centers/premults each
        # view to a common canonical framing (skips the gated BiRefNet because alpha
        # is already present). Don't thumbnail — that leaves the object un-centered.
        img = PILImageOps.exif_transpose(PILImage.open(io.BytesIO(b)))
        return rembg_remove(img.convert("RGBA"))

    images = [_prep(b) for b in images_bytes]
    print(f"[rembg] {len(images)} images preprocessed, sizes={[img.size for img in images]}")

    model_dir = snapshot_download("microsoft/TRELLIS.2-4B")
    _patch_trellis2(model_dir)

    from trellis2.pipelines import Trellis2ImageTo3DPipeline
    _add_multi_image(Trellis2ImageTo3DPipeline)

    pipe = Trellis2ImageTo3DPipeline.from_pretrained(model_dir)
    pipe.cuda()
    gpu_name = torch.cuda.get_device_name(0)
    print(f"GPU: {gpu_name}  N={len(images)}  mode={mode}  pipeline_type={pipeline_type}")

    ss_params = {'steps': ss_steps} if ss_steps else {}
    slat_params = {'steps': slat_steps} if slat_steps else {}

    t0 = time.time()
    out = pipe.run_multi_image(
        images, pipeline_type=pipeline_type, slat_mode=mode, preprocess_image=True,
        sparse_structure_sampler_params=ss_params,
        shape_slat_sampler_params=slat_params,
    )
    elapsed = time.time() - t0
    mesh = out[0]
    print(f"[multi] inference: {elapsed:.1f}s  vertices={len(mesh.vertices)}")

    mesh.simplify(16_777_216)
    glb_scene = o_voxel.postprocess.to_glb(
        vertices=mesh.vertices, faces=mesh.faces, attr_volume=mesh.attrs,
        coords=mesh.coords, attr_layout=mesh.layout, voxel_size=mesh.voxel_size,
        aabb=[[-0.5,-0.5,-0.5],[0.5,0.5,0.5]],
        decimation_target=decimation_target, texture_size=1024, remesh=True, remesh_band=1, remesh_project=0,
    )
    buf = io.BytesIO()
    glb_scene.export(buf, file_type="glb")

    hf_cache.commit()
    return {"gpu": gpu_name, "elapsed_s": elapsed, "glb": buf.getvalue()}


# ---------------------------------------------------------------------------
# Local entrypoints
# ---------------------------------------------------------------------------

@app.local_entrypoint()
def main():
    BASE = pathlib.Path(__file__).parent
    img_path = pathlib.Path("/Users/benjaminwhite/Downloads/IMG_1883.JPG")
    image_bytes = img_path.read_bytes()

    print("Running TRELLIS.2-4B 512 vs 1024 comparison on Modal …")
    result = run_comparison.remote(image_bytes=image_bytes)

    for res in ("512", "1024"):
        path = BASE / f"trellis2_oreo_single_{res}.glb"
        path.write_bytes(result[f"glb_{res}"])
        print(f"[{res}] {result[f'elapsed_{res}']:.1f}s  → saved {path}")

    print(f"\nGPU: {result['gpu']}")
    print("Open the two GLBs in a viewer (e.g. drag into https://gltf-viewer.donmccurdy.com) to compare.")


@app.local_entrypoint()
def main_multi():
    """
    Multi-image test. Edit img_paths to point to 2-4 views of the same object.
    Run with: python3 -m modal run modal_vram_test_t2.py::main_multi
    """
    BASE = pathlib.Path(__file__).parent
    img_paths = [
        pathlib.Path("/Users/benjaminwhite/Downloads/IMG_1887.JPG"),
        pathlib.Path("/Users/benjaminwhite/Downloads/IMG_1888.JPG"),
        pathlib.Path("/Users/benjaminwhite/Downloads/IMG_1889.JPG"),
        pathlib.Path("/Users/benjaminwhite/Downloads/IMG_1890.JPG"),
    ]
    images_bytes = [p.read_bytes() for p in img_paths]

    print(f"Running TRELLIS.2-4B multi-image ({len(images_bytes)} views) on Modal …")
    result = run_multi_image_test.remote(
        images_bytes=images_bytes,
        pipeline_type=None,         # model default (cascade); try '1536_cascade' for more resolution
        mode="multidiffusion",      # better cross-view surface fusion (N× slat cost; safe — can't shrink occupancy)
        ss_steps=25,                # sparse structure (occupancy) — keep moderate
        slat_steps=50,              # shape detail — main quality knob
        decimation_target=1_000_000,  # eval at high detail; drop to 200_000 for print-grade STL
    )

    out_path = BASE / f"trellis2_multi_{len(images_bytes)}views_cascade_oreo_hq.glb"
    out_path.write_bytes(result["glb"])
    print(f"[multi] {result['elapsed_s']:.1f}s  → saved {out_path}")
    print(f"GPU: {result['gpu']}")
