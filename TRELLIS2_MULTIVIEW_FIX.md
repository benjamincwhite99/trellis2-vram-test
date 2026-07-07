# TRELLIS.2 Multi-View Fix — Patch Handoff

Prepared 2026-06-29. Target file: `modal_vram_test_t2.py` (this directory).

Symptom being fixed: multi-view runs produce **extremely low vertex count** and
**wrong geometry** (model guesses the shape). Single-image runs are fine.

This was diagnosed against the **actual** TRELLIS v1 and TRELLIS.2 source
(`trellis_image_to_3d.py`, `trellis2_image_to_3d.py`, both
`classifier_free_guidance_mixin.py`). The earlier `TRELLIS2_MULTIVIEW.md`
guide had one wrong assumption (see Bug 2) — trust this file over it.

---

## STATUS: all fixes applied to `modal_vram_test_t2.py` (2026-06-29)

Bugs 1–7 below are **already implemented** in the script. The "Root cause" and
"The patch" sections are the rationale/reference — you do not need to re-apply
them. Go straight to **HOW TO RUN THE TESTS** below.

What's live in the script now:
- `run_multi_image` injects the sparse-structure sampler (no mean-pool);
  `ss_mode='stochastic'`, `slat_mode='stochastic'` defaults.
- `inject_sampler_multi_image` is signature-agnostic (passes CFG params through).
- `_prep` does `rembg` → RGBA only (no thumbnail); call uses `preprocess_image=True`
  so the pipeline crops/centers/premults each view to a common framing.
- `main_multi` and `run_multi_image_test` pass `pipeline_type=None` → model's
  cascade default (the 4× upsample that produces millions of verts).

---

## HOW TO RUN THE TESTS

All runs are on Modal (A10G). App is already built/cached. Edit image paths in the
local entrypoints first (`main` = single image, `main_multi` = 2–4 views of ONE object).

### Test 1 — baseline single image (sanity / reference vertex count)
```bash
python3 -m modal run modal_vram_test_t2.py::main
```
- Runs `run_comparison`: straight 512 and 1024 (NOT cascade).
- Note the printed `vertices=` for 1024. This is your straight-1024 reference
  (chair ≈ 3.2M, nobg mug ≈ 0.8M — object-dependent).

### Test 2 — multi-view, the main event
```bash
python3 -m modal run modal_vram_test_t2.py::main_multi
```
- Uses `pipeline_type=None` → cascade default, `ss_mode/slat_mode='stochastic'`,
  `preprocess_image=True`.
- **Watch `vertices=`.** With cascade it should be in the millions for a detailed
  object. Compare against a *cascade* single-image run, NOT the straight-1024
  numbers (apples to apples — see Bug 7).
- Open the saved `.glb` in https://gltf-viewer.donmccurdy.com and eyeball geometry.

### Test 3 — confirm all views reach the sampler (one-time instrumentation)
Temporarily add inside `_new` in `inject_sampler_multi_image`:
```python
print(sampler_name, "cond", cond.shape, "-> view", cond[i:i+1].shape)
```
Re-run Test 2. Confirm `cond.shape[0] == N` (number of views, e.g. 4), not 1.
If it prints 1, the views aren't being fused — stop and report. Remove the print after.

### Test 4 — A/B the geometry levers (only if Test 2 geometry is still off)
Run these one at a time, compare GLBs side by side. Edit the call in
`run_multi_image_test` (or expose as args):
| Change | Why |
|---|---|
| `slat_mode='multidiffusion'` | smoother surface fusion; N× slower on slat only |
| more diffusion steps via `shape_slat_sampler_params={'steps': 25}` | default is low (~12); more steps = more coherent |
| `pipeline_type='1024'` (straight) vs `None` (cascade) | isolate whether weirdness is cascade-specific |

**Do NOT set `ss_mode='multidiffusion'`** — it collapses vertex count (Bug 6).

### What "good" looks like
- Vertex count in the same ballpark as a cascade single-image run of a comparable object.
- Geometry coherent from all sides (the point of multi-view): back/sides match the
  input photos instead of being hallucinated.
- STL passes the existing pymeshlab watertight check.

### If it fails
- **Crash in injection / TypeError on guidance params** → the signature-agnostic
  `inject_sampler_multi_image` wasn't applied; re-check against "The patch" below.
- **Vertices still ~hundreds of K** → confirm `pipeline_type=None` actually resolved
  to a cascade type (print `pipeline_type` after the `or self.default_pipeline_type`
  line), and that `ss_mode` is stochastic.
- **OOM** → `low_vram=True` is the default and required on 16 GB; cascade uses more —
  if A10G OOMs, drop to `pipeline_type='1024'` straight to confirm the rest works.

---

## QUALITY KNOBS (after baseline multi-view works)

Baseline cascade multi-view ≈ 10 min on A10G, ~4M raw verts, coherent geometry.
To push quality higher, `run_multi_image_test` now exposes these args (all wired
into `main_multi` already with the recommended quality preset):

| Arg | Default | Quality preset | Effect / cost |
|---|---|---|---|
| `mode` (slat_mode) | `'stochastic'` | `'multidiffusion'` | Averages all views per step on the *surface* stage → better cross-view fusion. **Safe** — can't shrink occupancy (coords fixed). ~N× the slat-stage time. |
| `slat_steps` | model default (~12) | `50` | **Main detail knob.** More diffusion steps = sharper, more coherent surface. ~linear time; diminishing past ~50. |
| `ss_steps` | model default (~12) | `25` | Sparse-structure (occupancy) steps. Keep moderate — this stage sets the shape, not fine detail. |
| `decimation_target` | `200_000` | `1_000_000` | **Exported GLB face budget.** Your "4M verts" is the *raw* mesh; export decimates to this. 200K = print-grade (an FDM printer can't resolve more); raise only for visual eval. |
| `pipeline_type` | `None` (cascade) | `'1536_cascade'` | Higher geometric resolution. Slower + more VRAM (watch the decoder on 16 GB). |

### Run the quality preset
`main_multi` is already set to the recommended preset:
```python
run_multi_image_test.remote(
    images_bytes=images_bytes,
    pipeline_type=None,            # try '1536_cascade' for more resolution
    mode="multidiffusion",
    ss_steps=25,
    slat_steps=50,
    decimation_target=1_000_000,
)
```
```bash
python3 -m modal run modal_vram_test_t2.py::main_multi
```
**Budget ~20–30 min** (up from 10): multidiffusion + ~4× the slat steps roughly
triples the slat stage.

### Tuning order (one change at a time, A/B the GLBs)
1. **Input views first** — the hard ceiling. Even ~90°-apart coverage at consistent
   height/lighting/distance beats more near-front shots; add a top-down view if the
   top has detail. The model can only stop hallucinating a surface a photo shows.
2. `slat_steps` 12 → 50.
3. `mode` stochastic → multidiffusion.
4. `decimation_target` up (eval only) to confirm raw detail is really there.
5. `pipeline_type='1536_cascade'` if VRAM/time allow.
6. **Masks** — rembg is on `u2net`; try `birefnet-general` or `alpha_matting=True`
   in `_prep` if silhouettes look soft (mask edge = geometry edge).

**Never** set `ss_mode='multidiffusion'` — it collapses vertex count (Bug 6).
Print/FDM note: for STL output keep `decimation_target=200_000`; the higher values
are for on-screen evaluation only.

---

## Root cause (ranked)

### Bug 1 — sparse-structure conditioning is mean-pooled. **This is the killer.**

In `_add_multi_image` → `run_multi_image`, current lines ~246-251:

```python
cond_ss = {'cond': cond_512['cond'].mean(dim=0, keepdim=True),
           'neg_cond': cond_512['neg_cond']}
coords = self.sample_sparse_structure(cond_ss, ss_res, 1, sparse_structure_sampler_params)
```

The sparse-structure stage decides **global occupancy** — how many voxels
exist, which becomes the vertex count. DINOv3 patch tokens are *spatially
indexed per view*: token (0,0) of the front view and token (0,0) of the back
view describe different physical points. Averaging them across views produces a
conditioning tensor the model never saw in training → it predicts a shrunken,
mushy occupancy → **few coords → low vertex count + wrong shape.** Every
reported symptom traces here.

v1 never averages. It injects the sparse-structure sampler exactly like the slat
sampler. The averaging was a workaround for an "emptying" problem the author
hit — but the workaround is what's actually emptying it. The real emptying was
almost certainly the earlier `cond_indices.pop(0)` exhaustion bug (already fixed
by the cycling counter); after that fix, proper injection works.

**Fix:** delete the `cond_ss` mean-pool; inject `sparse_structure_sampler` and
pass the full `cond_512` (all N views), with **`ss_mode='stochastic'`** — see Bug 6
for why multidiffusion is wrong specifically at this stage.

### Bug 2 — `multidiffusion` mode is dead/crashing code.

Current multidiffusion `_new` signature (lines ~187-202):

```python
def _new(inst, model, x_t, t, cond, neg_cond,
         guidance_strength, guidance_interval, guidance_rescale=0.0, **kwargs):
    if guidance_interval[0] <= t <= guidance_interval[1]:
        ...
```

TRELLIS.2's real CFG `_inference_model` is:

```python
def _inference_model(self, model, x_t, t, cond, neg_cond,
                     guidance_strength, guidance_rescale=0.0, **kwargs)
```

**There is no `guidance_interval` in TRELLIS.2.** That parameter was a v1-only
thing the old `TRELLIS2_MULTIVIEW.md` doc carried over by mistake. Selecting
`mode='multidiffusion'` today will `TypeError`/`IndexError`. The pipeline has
been silently stuck on stochastic.

### Bug 3 — the injection hardcodes CFG param names it shouldn't touch.

In **both** v1 and v2, `sampler._inference_model` is the *CFG-combining* method
(it calls the raw model internally and mixes cond/neg_cond). So the patch only
needs to **slice `cond` to one view and pass everything else through untouched**
— `neg_cond`, `guidance_strength`, `guidance_rescale` ride along in `**kwargs`.
Hardcoding the CFG param names is what made the port version-fragile and broke
multidiffusion. The rewrite below is signature-agnostic and works on v1 and v2
unchanged.

### Bug 5 — views are not normalized to a common framing. **Fixes "weird geometry."**

Symptom after Bug 1 is fixed: vertex count is back to normal but geometry is
warped/weird. Cause: `_prep` does `rembg` + `thumbnail((1024,1024))`, which keeps
the object wherever it floated in the original photo at whatever scale. TRELLIS
has **no camera-pose conditioning** — it fuses view features *positionally*, so
each view must present the object in the same canonical framing.

The pipeline's own `preprocess_image` already does this normalization:
1. find the object's alpha bounding box,
2. crop to a **square centered on the object** (tight 1× crop),
3. premultiply alpha (composite onto black).

Critically, `preprocess_image` **skips the stubbed/gated BiRefNet when the image
already has a non-opaque alpha channel** (`has_alpha=True` branch). So feed it an
rembg'd RGBA image and it normalizes without ever touching the gated model.

**Fix:**
- In `_prep`: `exif_transpose` → `rembg` → return the RGBA result. **Drop the
  `thumbnail((1024,1024))` line.**
- Call `run_multi_image(images, preprocess_image=True)` (not `False`). Each view
  gets identical canonical framing; the gated model is never loaded.

```python
def _prep(b):
    from PIL import Image as PILImage, ImageOps
    img = ImageOps.exif_transpose(PILImage.open(io.BytesIO(b)))
    return rembg_remove(img.convert("RGBA"))   # RGBA out; pipeline crops/centers/premults

images = [_prep(b) for b in images_bytes]
out = pipe.run_multi_image(images, pipeline_type=pipeline_type, preprocess_image=True)
```

This also makes the Bug 4 EXIF fix moot for the thumbnail path (no thumbnail anymore).

### Bug 6 — `multidiffusion` on the sparse-structure stage collapses vertex count.

Symptom: vertex count far too low (e.g. ~300K where a comparable single-image run
gives millions). Cause: `multidiffusion` *averages* the occupancy prediction
across all N views every diffusion step. When views disagree (front vs back), the
averaged logits sit near the occupancy threshold and a large fraction of voxels
fall **below** it → far fewer coords → far fewer vertices. Averaging effectively
keeps "only what all views agree on," a much smaller volume.

**Fix:** use `ss_mode='stochastic'` for the sparse-structure stage (v1's choice
for exactly this reason). Reserve `multidiffusion` for the *slat* stage only if
you want it — slat refines features on a fixed coordinate set, so it can't shrink
occupancy. Geometry coherence is handled by the Bug 5 normalization, not by
multidiffusion at the occupancy stage.

**Also check before concluding vertex count is wrong:**
- **`pipeline_type`.** TRELLIS.2's multi-million vertex counts come mostly from
  the **cascade** path — `sample_shape_slat_cascade` runs
  `upsample(slat, upsample_times=4)`, 4×-ing the coords. Straight `"1024"` does
  NOT upsample. For high-vertex output use `'1024_cascade'` or `'1536_cascade'`.
  Compare like-for-like: a straight-1024 multi-view run vs a cascade single-image
  run is not a fair comparison.
- **Object + input cleanliness.** Per the findings table, raw vertex count swings
  10×+ by object (chair 3.2M vs nobg mug 809K at the same 1024 setting). A
  4-phone-photo object is not comparable to a clean chair product shot.

Recommended high-vertex multi-view config:
`ss_mode='stochastic'`, `slat_mode='stochastic'`, `pipeline_type='1024_cascade'`,
plus Bug 5 normalization.

### Bug 7 — `main_multi` overrides `pipeline_type`, disabling the cascade upsample.

`main_multi` / `run_multi_image_test` pass `pipeline_type="1024"`. Straight
`"1024"` does NOT run `sample_shape_slat_cascade`, so it skips the
`upsample(slat, upsample_times=4)` step — the source of TRELLIS.2's multi-million
vertex counts. Base TRELLIS.2 `run()` with no `pipeline_type` uses the model's
`default_pipeline_type` (a cascade type for TRELLIS.2-4B); that is what produced
the ~18M-vertex chair.

**Fix:** pass `pipeline_type=None` so it falls through to
`self.default_pipeline_type` — match-for-match with base `run()`. Expect it to be
several× slower than straight-1024 (two shape passes + 4× upsample + per-view
rotation); that work is where the vertices come from.

### Bug 4 — minor

- Line ~397: `PILImage.ImageOps.exif_transpose(...)` — `ImageOps` is **not** an
  attribute of `PIL.Image`; this raises `AttributeError`. Use `from PIL import
  ImageOps` and call `ImageOps.exif_transpose(...)`.
- Shape-only mode (`include_texture=False`) still runs the full texture sampler
  just to discard it — wasted minutes per run. Acceptable for now; optimize later
  with a `decode_shape_only` path if needed.

---

## The patch

### Step 1 — replace `_add_multi_image` entirely

Replace the whole `_add_multi_image(pipeline_class)` function (current lines
~159-302) with this. Note: the `num_steps` argument is gone everywhere — the
cycling counter doesn't need it.

```python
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

        if mode == 'stochastic':                # one view per step, rotating. cheap.
            step = [0]
            def _new(inst, model, x_t, t, cond, **kwargs):
                i = step[0] % num_images
                step[0] += 1
                return old(model, x_t, t, cond=cond[i:i+1], **kwargs)
        elif mode == 'multidiffusion':          # all views every step, averaged. N× cost.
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
        ss_mode='stochastic',          # IMPORTANT: stochastic, NOT multidiffusion — see Bug 6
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

        # FIX #1: inject the sparse-structure sampler instead of mean-pooling features.
        # Use ss_mode='stochastic' (see Bug 6) — multidiffusion shrinks occupancy.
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
            else:  # cascade: both internal calls pass their own cond, injection sees the right tensor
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
```

### Step 2 — fix EXIF call in `_prep` (inside `run_multi_image_test`, ~line 395)

Current:
```python
from PIL import Image as PILImage
...
img = PILImage.ImageOps.exif_transpose(img)   # AttributeError
```
Change to add `ImageOps` to the import and call it directly:
```python
from PIL import Image as PILImage, ImageOps
...
img = ImageOps.exif_transpose(PILImage.open(io.BytesIO(b)))
img = rembg_remove(img.convert("RGBA"))
img.thumbnail((1024, 1024), PILImage.LANCZOS)
```

### Step 3 — `run_multi_image_test` call site is unchanged

`pipe.run_multi_image(images, pipeline_type=pipeline_type, mode=mode, ...)` →
note the new signature uses `ss_mode` / `slat_mode`, not a single `mode`. Either
update the call to pass `slat_mode=mode` (and let `ss_mode` default to
`multidiffusion`), or drop the `mode` plumbing and use the defaults. Defaults are
the recommended starting point.

---

## Validation (do this, in order)

1. **Run** on Modal with the same 4 oreo views, `pipeline_type="1024"`. Watch the
   printed `vertices=` line.
   **Target:** same order of magnitude as the single-image 1024 mug
   (~600K–800K verts). Back in that range ⇒ Bug 1 fixed.
2. **One-time conditioning print** inside `_new` to prove all views reach the
   sampler:
   ```python
   print(sampler_name, cond.shape, '→', cond[i:i+1].shape)
   ```
   Confirm `cond.shape[0] == N` (4), not 1. Remove after confirming.
3. **`ss_mode` must be `'stochastic'`** (Bug 6). Do NOT use `multidiffusion` on
   sparse structure — it collapses vertex count. If vertices are still low, the
   cause is `pipeline_type` (use a cascade type for the 4× upsample) or the object
   itself, not the injection. Confirm with a like-for-like single-image cascade run.
4. **STL printability** through the existing pymeshlab pass (watertight, no
   degenerate faces).

## Known unknowns (cheap to verify at runtime)
- Whether the cascade HR pass wants `slat_mode='multidiffusion'` too — test only
  if `1024_cascade` geometry looks soft.
- DINOv3 patch count at 512 vs 1024 — the `cond.shape` print in step 2 confirms
  slicing is valid before trusting a full run.

---

## Why the rewrite is correct (reference)

- v1 `inject_sampler_multi_image` wraps `sampler._inference_model`, which is the
  **CFG mixin's** method (`super()._inference_model` called twice inside). v1
  stochastic does one `cond[idx:idx+1]` per step and leaves `neg_cond` ([:1])
  intact — exactly what the rewrite does, minus the version-specific param names.
- TRELLIS.2 keeps the same structure: CFG `_inference_model(cond, neg_cond,
  guidance_strength, guidance_rescale=0.0, **kwargs)`. Passing `**kwargs` through
  untouched means the patch needs zero knowledge of these names.
- `sample_sparse_structure(cond, resolution, num_samples, sampler_params)` and
  `sample_shape_slat_cascade(lr_cond, cond, flow_lr, flow, lr_res, res, coords,
  params, max_num_tokens)` signatures confirmed against current
  `trellis2_image_to_3d.py`.
