# AI reconstruction worker

Geometry-only reconstruction from one photo, a photo set, ZIP, or orbit video
to a watertight, print-scaled binary STL. This worker is independent of
`reconstruction_pipeline.py` and writes only beneath `jobs-ai/`.

## Current status

Phase A/B code is present: resumable jobs, video extraction, sharpness and
viewpoint selection, BiRefNet matting, TRELLIS.2 multi-view sampling, mesh
repair, 100 mm print normalization, fail-closed STL export, and quality
reports. The CPU test suite can run without loading the AI model.

Phase 0 is verified on the local RTX 5070 Ti. The 512 smoke produced 562,958
vertices in 55.2 seconds at 2.65 GiB peak VRAM, and a full fast-preset
single-photo run produced a gated 100 mm binary STL. See `ENVIRONMENT.md` for
the exact source commits, compatibility patches, and version freeze.

## One-time WSL setup

Requirements: Ubuntu 24.04 under WSL2, NVIDIA GPU passthrough, CUDA toolkit,
Python 3.11, ffmpeg, Git, build tools, roughly 40 GB WSL memory, and access to
the gated DINOv3 model on Hugging Face.

From the repository root inside WSL:

```bash
bash aiworker/setup_env.sh
```

If setup stops at Hugging Face authentication, accept the DINOv3 model terms,
log in, and rerun the same command. Completed build steps are stamped and
skipped. The AI environment lives at `~/aiworker/.venv`; it does not modify
the photogrammetry environment.

## Run a job

```bash
~/aiworker/.venv/bin/python aiworker/cli.py \
  --input IMG_1901.MOV \
  --preset default \
  --job-dir jobs-ai/phoenix-default
```

Single-photo smoke:

```bash
~/aiworker/.venv/bin/python aiworker/cli.py \
  --input /path/to/object.png \
  --preset fast \
  --job-dir jobs-ai/photo-smoke
```

Re-running the same command resumes from valid manifests. Changing parameters
with the same job directory rebuilds the pipeline so stale artifacts are not
silently reused.

Presets:

- `fast`: 512, 4 conditioning views, intended for smoke runs.
- `default`: 1024 cascade, 8 conditioning views, intended production preset.
- `quality`: 1536 cascade and multidiffusion shape refinement; slow and
  expected to exceed the 20-minute target.

Successful output is `jobs-ai/<job>/exports/model.stl`. Diagnostics are in
`reports/quality.json`, `exports/export_manifest.json`, stage manifests under
`metadata/manifests/`, and stage logs under `logs/`.

## Test without the model

In the completed AI-worker environment:

```bash
~/aiworker/.venv/bin/python -m pytest -q aiworker/tests
```

These tests cover selection gates, mask QA, print transforms and STL gates,
resume invalidation, ZIP safety, and import isolation. They do not download
weights or initialize CUDA.

## Expected failure codes

- `A1xx`: unreadable or insufficient input.
- `A2xx`: blur or viewpoint-selection failure.
- `A3xx`: object matting failure.
- `A4xx`: generation OOM or degenerate geometry.
- `A501`: final mesh failed the watertight/winding export gate.
- `A999`: unexpected internal error; inspect the matching stage log.

The export gate is deliberately fail-closed: a broken mesh is reported, never
shipped as an STL.
