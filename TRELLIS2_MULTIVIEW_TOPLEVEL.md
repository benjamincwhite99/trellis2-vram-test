# TRELLIS.2 Multi-View Port

Prepared 2026-06-25. Goal: add `run_multi_image()` to TRELLIS.2 by porting the mechanism from TRELLIS v1.

---

## Background

TRELLIS v1 ships native multi-view support (`run_multi_image`). TRELLIS.2 is the newer, higher-quality model (4B params, 1024³ resolution, better geometry) but dropped multi-view. The community has been asking for it — the GitHub issue has 9 comments and no Microsoft response. Previous community attempts either disappeared or are broken.

This document is a complete implementation guide based on a full read of both pipelines' source code. The port is ~100 lines of glue code, no model changes, no training required.

---

## Key Repos

- **TRELLIS v1 (source of multi-view logic):** https://github.com/microsoft/TRELLIS
- **TRELLIS.2 (target):** https://github.com/microsoft/TRELLIS.2
- **TRELLIS.2 model on HuggingFace:** https://huggingface.co/microsoft/TRELLIS.2-4B
- **Community HF Space (v1 multi-view demo, what we validated):** https://huggingface.co/spaces/trellis-community/TRELLIS
- **Multi-view issue on TRELLIS.2:** https://github.com/microsoft/TRELLIS.2/issues/10
- **Hunyuan3D multi-view broken issue (for reference):** https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1/issues/143

---

## How v1 Multi-View Works (the mechanism to port)

Read this first: `trellis/pipelines/trellis_image_to_3d.py` in the v1 repo.

The mechanism is **not** a model architecture change. It is entirely inference-time sampler manipulation via a context manager.

### Step 1 — `get_cond` accepts a list

```python
cond = self.get_cond(images)  # images = List[PIL.Image]
# Returns {'cond': [N_images, N_patches, D], 'neg_cond': [N_images, N_patches, D]}
```

`encode_image` batches all images through DINOv2 together, returning shape `[N, patches, D]`. This already works in TRELLIS.2 — `DinoV2FeatureExtractor.__call__` and `DinoV3FeatureExtractor.__call__` both accept `List[Image.Image]` natively.

### Step 2 — `inject_sampler_multi_image` monkey-patches `_inference_model`

```python
@contextmanager
def inject_sampler_multi_image(self, sampler_name, num_images, num_steps, mode='stochastic'):
    sampler = getattr(self, sampler_name)
    sampler._old_inference_model = sampler._inference_model

    if mode == 'stochastic':
        cond_indices = (np.arange(num_steps) % num_images).tolist()
        def _new_inference_model(self, model, x_t, t, cond, **kwargs):
            cond_idx = cond_indices.pop(0)
            return self._old_inference_model(model, x_t, t, cond=cond[cond_idx:cond_idx+1], **kwargs)

    elif mode == 'multidiffusion':
        def _new_inference_model(self, model, x_t, t, cond, neg_cond, cfg_strength, cfg_interval, **kwargs):
            if cfg_interval[0] <= t <= cfg_interval[1]:
                preds = [FlowEulerSampler._inference_model(self, model, x_t, t, cond[i:i+1], **kwargs)
                         for i in range(len(cond))]
                pred = sum(preds) / len(preds)
                neg_pred = FlowEulerSampler._inference_model(self, model, x_t, t, neg_cond, **kwargs)
                return (1 + cfg_strength) * pred - cfg_strength * neg_pred
            else:
                preds = [FlowEulerSampler._inference_model(self, model, x_t, t, cond[i:i+1], **kwargs)
                         for i in range(len(cond))]
                return sum(preds) / len(preds)

    sampler._inference_model = _new_inference_model.__get__(sampler, type(sampler))
    yield
    sampler._inference_model = sampler._old_inference_model
    delattr(sampler, '_old_inference_model')
```

**stochastic**: each diffusion step rotates through one image's features (`step % N_images`). Fast — same cost as single-image.

**multidiffusion**: each step runs the model N times (once per image) and averages predictions. N× slower but more principled.

### Step 3 — `run_multi_image` wraps it all

```python
def run_multi_image(self, images, ...):
    images = [self.preprocess_image(i) for i in images]
    cond = self.get_cond(images)            # [N, patches, D]
    cond['neg_cond'] = cond['neg_cond'][:1] # only one neg_cond needed
    
    with self.inject_sampler_multi_image('sparse_structure_sampler', N, ss_steps, mode):
        coords = self.sample_sparse_structure(cond, ...)
    with self.inject_sampler_multi_image('slat_sampler', N, slat_steps, mode):
        slat = self.sample_slat(cond, coords, ...)
    return self.decode_slat(slat, formats)
```

---

## What's Different in TRELLIS.2 (the deltas to handle)

### 1. Three samplers instead of two

v1 has: `sparse_structure_sampler`, `slat_sampler`

v1.2 has: `sparse_structure_sampler`, `shape_slat_sampler`, `tex_slat_sampler`

For FDM printing (single-material), **skip `tex_slat_sampler` injection** — texture gets thrown away anyway. For color/resin, inject it too with `cond_1024`.

### 2. Cascade pipeline uses two cond objects

v1.2's `run()` generates TWO cond tensors at different resolutions:

```python
cond_512  = self.get_cond([image], 512)   # used for sparse structure + LR shape pass
cond_1024 = self.get_cond([image], 1024)  # used for HR shape pass + texture
```

For `run_multi_image`, pass the full image list to both:

```python
cond_512  = self.get_cond(images, 512)    # [N, patches_512, D]
cond_1024 = self.get_cond(images, 1024)   # [N, patches_1024, D]
cond_512['neg_cond']  = cond_512['neg_cond'][:1]
cond_1024['neg_cond'] = cond_1024['neg_cond'][:1]
```

### 3. Parameter name changes in multidiffusion mode

The CFG mixin in v1.2 renamed the parameters. Update when writing the new `_new_inference_model`:

| v1 name | v1.2 name |
|---|---|
| `cfg_strength` | `guidance_strength` |
| `cfg_interval` | `guidance_interval` |
| *(not present)* | `guidance_rescale=0.0` |

### 4. `_inference_model` signature — confirmed identical

`FlowEulerSampler._inference_model` in v1.2:
```python
def _inference_model(self, model, x_t, t, cond=None, **kwargs):
    t = torch.tensor([1000 * t] * x_t.shape[0], device=x_t.device, dtype=torch.float32)
    return model(x_t, t, cond, **kwargs)
```
Same as v1. The monkey-patch target is the same.

---

## Implementation Plan

All changes go in one file: `trellis2/pipelines/trellis2_image_to_3d.py`

### Task 1 — Add `inject_sampler_multi_image` (~40 lines)

Copy from v1's `trellis/pipelines/trellis_image_to_3d.py`, update:
- `cfg_strength → guidance_strength`
- `cfg_interval → guidance_interval`
- Add `guidance_rescale=0.0` to the multidiffusion `_new_inference_model` signature
- Import `FlowEulerSampler` at top of file (needed for the multidiffusion direct call)

### Task 2 — Add `run_multi_image` (~80 lines)

Adapt from v1's `run_multi_image`, accounting for:
- Two cond objects (`cond_512`, `cond_1024`)
- Three-sampler injection
- Cascade pipeline stages (`sample_shape_slat_cascade` vs `sample_shape_slat`)
- Skip `tex_slat_sampler` injection for shape-only (FDM) mode

Rough skeleton:

```python
@torch.no_grad()
def run_multi_image(
    self,
    images: List[Image.Image],
    num_samples: int = 1,
    seed: int = 42,
    sparse_structure_sampler_params: dict = {},
    shape_slat_sampler_params: dict = {},
    tex_slat_sampler_params: dict = {},
    preprocess_image: bool = True,
    mode: Literal['stochastic', 'multidiffusion'] = 'stochastic',
    pipeline_type: Optional[str] = None,
    include_texture: bool = False,   # False = shape-only, good for FDM
    max_num_tokens: int = 49152,
) -> List[MeshWithVoxel]:
    pipeline_type = pipeline_type or self.default_pipeline_type

    if preprocess_image:
        images = [self.preprocess_image(img) for img in images]

    N = len(images)
    torch.manual_seed(seed)

    cond_512  = self.get_cond(images, 512)
    cond_1024 = self.get_cond(images, 1024) if pipeline_type != '512' else None
    cond_512['neg_cond']  = cond_512['neg_cond'][:1]
    if cond_1024 is not None:
        cond_1024['neg_cond'] = cond_1024['neg_cond'][:1]

    ss_steps = {**self.sparse_structure_sampler_params, **sparse_structure_sampler_params}.get('steps')
    ss_res = {'512': 32, '1024': 64, '1024_cascade': 32, '1536_cascade': 32}[pipeline_type]

    with self.inject_sampler_multi_image('sparse_structure_sampler', N, ss_steps, mode):
        coords = self.sample_sparse_structure(cond_512, ss_res, num_samples, sparse_structure_sampler_params)

    slat_steps = {**self.shape_slat_sampler_params, **shape_slat_sampler_params}.get('steps')

    if pipeline_type == '512':
        with self.inject_sampler_multi_image('shape_slat_sampler', N, slat_steps, mode):
            shape_slat = self.sample_shape_slat(
                cond_512, self.models['shape_slat_flow_model_512'], coords, shape_slat_sampler_params
            )
        res = 512
    elif pipeline_type == '1024':
        with self.inject_sampler_multi_image('shape_slat_sampler', N, slat_steps, mode):
            shape_slat = self.sample_shape_slat(
                cond_1024, self.models['shape_slat_flow_model_1024'], coords, shape_slat_sampler_params
            )
        res = 1024
    elif pipeline_type in ('1024_cascade', '1536_cascade'):
        target_res = 1024 if pipeline_type == '1024_cascade' else 1536
        # LR pass uses cond_512, HR pass uses cond_1024
        # sample_shape_slat_cascade runs two internal sampler calls;
        # inject for both by temporarily wrapping the method or
        # splitting into two explicit inject blocks (preferred — avoids deep patching).
        with self.inject_sampler_multi_image('shape_slat_sampler', N, slat_steps, mode):
            shape_slat, res = self.sample_shape_slat_cascade(
                cond_512, cond_1024,
                self.models['shape_slat_flow_model_512'],
                self.models['shape_slat_flow_model_1024'],
                512, target_res,
                coords, shape_slat_sampler_params, max_num_tokens
            )

    if include_texture:
        tex_steps = {**self.tex_slat_sampler_params, **tex_slat_sampler_params}.get('steps')
        with self.inject_sampler_multi_image('tex_slat_sampler', N, tex_steps, mode):
            tex_slat = self.sample_tex_slat(
                cond_1024, self.models[f'tex_slat_flow_model_{min(res, 1024)}'],
                shape_slat, tex_slat_sampler_params
            )
    else:
        # Shape-only: generate a zero texture slat (correct dims, blank PBR)
        # or re-use single-image tex sampling — see NOTE below
        tex_slat = self.sample_tex_slat(
            cond_512[:1] if cond_1024 is None else cond_1024[:1],
            self.models[f'tex_slat_flow_model_{min(res, 1024)}'],
            shape_slat, tex_slat_sampler_params
        )

    torch.cuda.empty_cache()
    return self.decode_latent(shape_slat, tex_slat, res)
```

**NOTE on shape-only tex pass:** `decode_latent` requires both `shape_slat` and `tex_slat`. For FDM output (STL, no color), running the tex sampler with just the first image's cond is fine — the texture is discarded at export time anyway. Alternatively, expose a `decode_shape_only` path that skips tex entirely and returns a plain `Mesh` instead of `MeshWithVoxel` — cleaner for the manufacturing worker.

### Task 3 — Wire into `server.py`

`server.py`'s `POST /generate` currently calls `pipeline.run(image, ...)`. Extend to:
- Accept `image[]` (multiple files in multipart)
- If `len(images) > 1`: call `pipeline.run_multi_image(images, ...)`
- Else: call `pipeline.run(images[0], ...)` as before

Also retire the deprecated `cgi.FieldStorage` in `server.py` while in there (it breaks on Python 3.13+) — replace with `email.message` multipart parsing or the `multipart` library.

---

## Known Unknowns

**1. Cascade injection correctness**

`sample_shape_slat_cascade` runs two internal sampler calls (LR at 512, HR at 1024) using different cond objects. A single `inject_sampler_multi_image` context wraps both, but the cond object switches mid-call inside the method. The injection sees whichever cond is passed at each call — this *should* work because each internal call passes the appropriate cond slice. Verify by printing cond shapes during a test run.

**2. DINOv3 batch behaviour**

TRELLIS.2 uses `DinoV3FeatureExtractor` (RoPE-based positional encoding) for some configs. DINOv3 processes images at variable resolution via RoPE — a batch of N images returns `[N, patches, D]` the same as DINOv2, but the patch count varies with `image_size`. Confirm the batch dimension behaves identically before relying on `cond[i:i+1]` slicing.

**3. Stochastic vs multidiffusion quality**

Stochastic is fast but mathematically loose (one view per step, rotating). Multidiffusion averages predictions which is more principled but N× slower and may over-smooth. Test both on 10–20 real inputs before picking a default. v1's default is stochastic — start there.

---

## Hardware Required

- **NVIDIA GPU with CUDA** — MPS (Apple) does not run TRELLIS.2. No exceptions.
- **16GB VRAM minimum** — runs 512³ and 1024³ cascade comfortably.
- **Recommended: RTX 4080 Super (16GB, Ada Lovelace)** — better transformer performance than 3090 at same VRAM tier, sufficient for shape-only FDM output. See WORKER_STRATEGY.md.
- **Validation option:** rent a cloud GPU (Vast.ai, Lambda Labs, RunPod) — a few hours at ~$0.40–0.80/hr to test before buying hardware.

---

## Validation Plan

1. Clone TRELLIS.2, install deps, confirm single-image `example.py` runs.
2. Add `inject_sampler_multi_image` and `run_multi_image` per above.
3. Run on 10–20 real inputs with 2–4 views each (front/back/side). Compare vs single-image output side-by-side.
4. Test stochastic vs multidiffusion mode.
5. Check STL output printability (watertight, no degenerate faces) via existing pymeshlab pass.
6. If quality improvement is real: open a PR against `microsoft/TRELLIS.2` or publish as a standalone fork.

---

## Files to Read Before Starting

In `microsoft/TRELLIS` (v1):
- `trellis/pipelines/trellis_image_to_3d.py` — `inject_sampler_multi_image` and `run_multi_image` are here. Copy these as the base.
- `trellis/pipelines/samplers/flow_euler.py` — `FlowEulerSampler._inference_model` (the patch target)

In `microsoft/TRELLIS.2` (target):
- `trellis2/pipelines/trellis2_image_to_3d.py` — full pipeline, where both new methods go
- `trellis2/pipelines/samplers/flow_euler.py` — confirms `_inference_model` is identical
- `trellis2/pipelines/samplers/classifier_free_guidance_mixin.py` — has the renamed CFG params
- `trellis2/modules/image_feature_extractor.py` — confirms `DinoV2/V3FeatureExtractor` accept `List[Image.Image]`

---

## Effort Estimate

| Task | Time |
|---|---|
| Add `inject_sampler_multi_image` (copy + rename params) | 30 min |
| Add `run_multi_image` (cascade + 3rd sampler) | 2–4 hrs |
| Update `server.py` multi-image multipart + retire cgi | 1–2 hrs |
| Validation on real inputs | 2–4 hrs |
| **Total** | **~1–2 days** |

---

## Context

- This work lives in the worker, not the web app. Web app (`outputs/printbridge/site/`) doesn't need to change for this — `server.py` already exposes `/generate` and the frontend just calls it.
- See WORKER_STRATEGY.md for the broader worker upgrade plan (model swap, manufacturing layer, fine-tuning).
- See HANDOFF.md for the full FotosCraft project state.
