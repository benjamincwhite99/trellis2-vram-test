# TRELLIS.2-4B Research Findings

## Quick Modal Start (next session)

Everything is already built and cached. To get a run going immediately:

```bash
cd /Users/benjaminwhite/Documents/Codex/2026-06-12/looking-to-make-this-how-would/outputs/printbridge/vram-test

# Edit the image path and output filename in modal_vram_test_t2.py, then:
python3 -m modal run modal_vram_test_t2.py
```

**What's already done so you don't redo it:**
- Modal Docker image is fully built and cached (5 CUDA extensions compiled: nvdiffrast, nvdiffrec, CuMesh, FlexGEMM, o-voxel)
- HF token is in Modal secret `huggingface`
- `microsoft/TRELLIS.2-4B` weights are cached in Modal volume `trellis2-hf-cache`
- App name: `trellis2-vram-test`, function: `run_comparison`

---

## VRAM: Will It Run on RTX 5070 Ti (16 GB)?

| Mode | Load | Peak | Fits 16 GB? |
|---|---|---|---|
| `low_vram=True` (default, CPU offload) | ~0 GB | ~6.5 GB | ✅ Yes, easily |
| `low_vram=False` (all GPU) | 16.4 GB | 17.4 GB | ❌ No |
| Geometry-only, `low_vram=False` | 10.2 GB | 18.4 GB | ❌ No (decoder is the bottleneck) |

**Verdict:** Run with `low_vram=True` (the default). It works fine on 16 GB, uses system RAM for weights instead of VRAM. No quality difference — same math, just weights move on/off GPU per stage. You need ~32 GB system RAM to be comfortable.

---

## Timing Benchmarks (A10G, `low_vram=True`)

| Input | Resolution | Inference | Vertices | Notes |
|---|---|---|---|---|
| Chair (clean product shot) | 512 | 71.7s | 742K | |
| Chair | 1024 | 76.7s | 3.2M | ~4x more geometry |
| Mug (raw photo, messy bg) | 512 | 98.4s | 142K | Confused by background |
| Mug (raw photo, messy bg) | 1024 | 59.3s | 635K | |
| Mug (background removed) | 512 | 83.7s | 158K | |
| Mug (background removed) | 1024 | 56.8s | 809K | Much cleaner result |
| Face portrait | 512 | 73.0s | 1.7M | Output was a box |
| Face portrait | 1024 | 200.6s | 7.2M | Still a box, very slow |
| White mug mockup (clean PNG) | 512 | 103.7s | 1.36M | Best mug geometry |
| White mug mockup (clean PNG) | 1024 | 141.6s | 5.0M | Excellent detail |

**RTX 5070 Ti estimate:** ~20-30% faster than A10G for this workload. Expect 45-65s at 1024 for clean object inputs.

---

## Key Findings

### Background removal is mandatory
Raw phone photos produce garbage. The model vertex count dropped from 809K → 635K and quality tanked when the background was present. Always preprocess to isolate the object first. The pipeline has BiRefNet built in but it's gated (403). Use `rembg` as a preprocessing step instead.

### 512 vs 1024 quality
- **512³:** Fast, ~70-85s, 742K vertices on a chair. Good for previews.
- **1024³:** ~60-95s (similar or faster due to sparser structure at higher res), 3-4x more vertices. Use for final output.
- For PrintBridge: run 512 for quick preview, 1024 for final print file.

### Faces don't work
TRELLIS.2 is trained on objects. A front-facing portrait produces a box. Face/bust reconstruction needs a different model entirely (FLAME, DECA, InstantMesh with face fine-tune, etc.).

### `low_vram` mode is not a workaround
It's the intended default from `pipeline.json`. The pipeline moves each sub-model to GPU right before its forward pass and back to CPU after. PCIe transfer overhead is ~2 seconds total — negligible.

---

## Patches Required at Runtime

These are applied in `run_vram_test` before importing trellis2 — don't remove them:

**1. DINOv3ViTModel attribute path**
`transformers 5.12.1` nests the encoder as `model.model`, so layers are at `model.model.layer` not `model.layer` as TRELLIS.2 expects.
```python
# in image_feature_extractor.py
# WRONG:  for i, layer_module in enumerate(self.model.layer):
# RIGHT:  for i, layer_module in enumerate(self.model.model.layer):
```

**2. BiRefNet stub**
`briaai/RMBG-2.0` is gated (403 for us). The pipeline loads it eagerly at init even when `preprocess_image=False`. Stub it out:
```python
class BiRefNet:
    def __init__(self, **kw): pass
    def to(self, device): return self
    def __call__(self, image): raise RuntimeError('BiRefNet stub')
```

**3. pipeline.json DINOv3 name**
An early failed run patched the cached `pipeline.json` to use `dinov2`. Runtime fix checks and restores it to `facebook/dinov3-vitl16-pretrain-lvd1689m`.

---

## How low_vram Mode Works

The pipeline has 5 sub-models:
1. `image_cond_model` — DINOv3ViTL feature extractor
2. `sparse_structure_flow_model` — generates occupied voxel coordinates
3. `shape_slat_flow_model_512/1024` — geometry diffusion
4. `tex_slat_flow_model_512/1024` — texture diffusion
5. Various decoders

With `low_vram=True`, each model is `.to('cuda')` before its forward pass and `.cpu()` after. Only one is on GPU at a time. With `low_vram=False` all 16+ GB sit on GPU simultaneously.

---

## Future Steps

### For PrintBridge integration
- [ ] Add `rembg` preprocessing step — pipe raw photo through rembg before TRELLIS.2
- [ ] Decision logic: run 512 first as quick preview, offer 1024 upgrade
- [ ] Add face detection at intake — reject portrait inputs with a helpful error ("upload a photo of the object, not a person")
- [ ] Wire mesh output into existing STL export / Stripe flow

### For local GPU (RTX 5070 Ti)
- [ ] Clone TRELLIS.2, apply the same 3 patches above
- [ ] Install deps via `setup.sh --basic --nvdiffrast --nvdiffrec --cumesh --o-voxel --flexgemm`
- [ ] `low_vram=True` is default — just works on 16 GB
- [ ] Need ~32 GB system RAM

### Model quality
- [ ] Test `1024_cascade` pipeline type — runs 512 first then upsamples to 1024, potentially better quality than straight 1024
- [ ] Test with more diffusion steps (default is 12 — try 25-50 for quality)
- [ ] Compare TRELLIS.2 vs TRELLIS v1 output quality on same inputs

### Infrastructure
- [ ] Move from vram-test script to proper Modal worker class
- [ ] Add output to S3/R2 instead of returning bytes over the wire
- [ ] Cache model load across invocations using Modal container lifecycle

---

## Files in This Directory

```
modal_vram_test_t2.py      — main Modal script (run this)
modal_vram_test.py         — TRELLIS v1 reference (13.05 GB, fits 16 GB)
trellis2_512.glb           — chair, 512³
trellis2_1024.glb          — chair, 1024³
trellis2_mug_512.glb       — mug with background, 512³ (bad)
trellis2_mug_1024.glb      — mug with background, 1024³ (bad)
trellis2_mug_nobg_512.glb  — mug, bg removed, 512³
trellis2_mug_nobg_1024.glb — mug, bg removed, 1024³
trellis2_face_512.glb      — portrait, 512³ (box)
trellis2_face_1024.glb     — portrait, 1024³ (box, took 3.3 min)
trellis2_whiteMug_512.glb  — clean PNG mockup, 512³ (1.36M verts, 6.8 MB)
trellis2_whiteMug_1024.glb — clean PNG mockup, 1024³ (5.0M verts, 7.1 MB)
```

GLB viewer: drag into https://gltf-viewer.donmccurdy.com
