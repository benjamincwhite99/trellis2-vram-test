# AI 3D Worker — Progress and Tomorrow's Handoff

Date: July 9, 2026

## Current state

The AI worker is installed, its core pipeline is operational, and both a single-photo test and the Phoenix multi-view video test completed successfully. The existing Ubuntu 24.04 WSL installation was reused; no second Ubuntu distribution was installed, and the other photogrammetry worker at `/home/ben/photo3d-pipeline` was left untouched.

The AI worker has its own isolated environment at:

`/home/ben/aiworker/.venv`

The Windows-side project is:

`C:\Users\Ben\Desktop\3d Model Pipeline Worker\aiworker`

## Phoenix output

Source video:

`C:\Users\Ben\Desktop\3d Model Pipeline Worker\IMG_1901.MOV`

Finished printable STL:

`C:\Users\Ben\Desktop\3d Model Pipeline Worker\jobs-ai\phase-b-phoenix\exports\model.stl`

Full quality report:

`C:\Users\Ben\Desktop\3d Model Pipeline Worker\jobs-ai\phase-b-phoenix\reports\quality.json`

Phoenix result:

- Job status: complete, with no warnings or stage errors
- Preset/backend: default, TRELLIS.2 multi-view, 1024 cascade
- Total wall time: 464.9 seconds
- Input: 33.05-second, 1920 × 1080 H.264 video
- Candidate frames: 198 at 6 FPS
- Coverage pool: 29 frames
- Matted views: 16/16 passed QA using the CUDA provider
- Conditioning views: 8
- Generated mesh: 189,532 triangles before repair
- Final STL: 179,304 triangles and 89,514 vertices
- Components: 1
- Watertight: yes
- Winding consistent: yes
- Degenerate faces: 0
- Boundary edges/loops: 0/0
- Non-manifold edges: 0
- Final dimensions: 100 × 53.15 × 40.15 mm
- Final file size: 8,965,284 bytes
- Proxy 150k-face self-intersection check: 1 possible pair

The single proxy intersection pair is the only quality item worth inspecting in a slicer tomorrow. It is not a pipeline failure: the exported model is watertight, manifold, consistently wound, and has no open boundary.

## Work completed

### Initial audit and worker completion

- Read the original `ai worker plan.txt`.
- Audited the partially completed `aiworker` implementation.
- Added the missing project README and automated tests.
- Brought the test suite to 19 passing tests.
- Added `jobs-ai/` to `.gitignore` so generated jobs do not pollute source control.

### Pipeline correctness and safety fixes

- Allowed valid single-photo inputs.
- Made job resume/cache behavior validate parameters and inputs instead of silently reusing incompatible work.
- Added safe ZIP extraction to prevent path traversal.
- Made FFmpeg and FFprobe execution shell-safe.
- Improved out-of-memory retry metadata and model-loading behavior.
- Added ONNX model preloading.
- Made JSON writes atomic to reduce corruption risk if a run is interrupted.
- Fixed post-processing of O-Voxel/TRELLIS seam vertices. Duplicate coordinates had made one coherent object appear to contain thousands of components; vertices are now merged before retaining the largest component.
- Added a regression test for the seam/component bug.

### Isolated GPU environment

- Reused the existing Ubuntu 24.04 WSL installation without reinstalling it.
- Kept the existing photogrammetry worker isolated and unchanged.
- Created the separate `/home/ben/aiworker/.venv` Python environment.
- Verified the RTX 5070 Ti with 16 GB VRAM.
- Installed and verified CUDA-enabled PyTorch 2.12.1 + cu132.
- Built and verified nvdiffrast, nvdiffrec, CuMesh, FlexGEMM, O-Voxel, and xformers.
- Added CUDA 13.3 compatibility fixes for source extension builds.
- Added `/usr/lib/wsl/lib` linking support for WSL's CUDA driver library.
- Added a narrow Torch header compatibility patch required by CUDA 13.3's compiler.
- Recorded exact dependency commits and the installed package freeze in `aiworker/ENVIRONMENT.md`.

Verified source revisions:

- TRELLIS.2: `75fbf0183001ed9876c8dbb35de6b68552ee08bd`
- CuMesh: `12289e1062f0603f2f0d0771b02e1395d247f26f`
- FlexGEMM: `6dd94a859c26ee8246888502eada3dd8ad85532e`

### Wi-Fi/download safeguards

Large model downloads repeatedly caused the Windows Wi-Fi adapter to remain unusable until a full PC restart. The setup flow now includes:

- Hugging Face Xet transfers disabled
- Download concurrency limited to one worker
- A temporary WSL-only traffic-control cap of approximately 40 Mbit/s during model downloads
- Automatic restoration/removal of that traffic limit when setup exits
- Reuse of already cached model files, avoiding unnecessary downloads

The guarded download completed successfully without reinstalling Ubuntu. Both TRELLIS.2 and the gated DINOv3 model are now cached. Normal AI inference uses the local cache and does not need to redownload those model weights.

### Validation completed

Phase 0 GPU smoke test:

- 512-resolution inference passed
- 562,958 vertices produced
- 55.2-second inference
- 2.65 GiB peak VRAM

ONNX matting:

- BiRefNet verified with `CUDAExecutionProvider`

Phase A single-photo pipeline:

- Output: `jobs-ai\phase-a-smoke-v2\exports\model.stl`
- Completed in 145.8 seconds
- 182,426 triangles
- 91,005 vertices
- One component
- Watertight and consistently wound
- No boundary or non-manifold edges
- Zero proxy self-intersections
- Scaled to 100 mm

Phase B Phoenix multi-view video:

- Completed successfully
- All 11 pipeline stages succeeded
- Output and quality details are listed above

## What remains for tomorrow

1. Open the Phoenix STL in the preferred slicer and visually inspect:
   - Overall Phoenix likeness and orientation
   - Thin features and small disconnected-looking details
   - The location, if visible, of the one proxy self-intersection pair
   - Whether the automatic 100 mm scale is appropriate

2. If desired, run a stricter mesh/self-intersection check or slicer repair on the Phoenix STL. Preserve the current STL as the known-good pipeline output.

3. Run the postponed sneaker/default multi-view validation using:

   Input:

   `C:\Users\Ben\Desktop\3d Model Pipeline Worker\IMG_1929.MOV`

   Intended job directory:

   `C:\Users\Ben\Desktop\3d Model Pipeline Worker\jobs-ai\phase-b-sneaker`

   A later resume reused all preprocessing and completed the model's geometry and texture
   sampling, but the WSL process exited with code 15 during decoding/export. It did not
   produce a mesh or STL. The guaranteed cleanup wrapper then terminated Ubuntu WSL, so
   no VM/GPU workload was left running overnight. The worker's validated resume logic
   will continue to reuse the compatible preprocessing stages, but GenerateMesh must run
   again tomorrow.

4. Review the sneaker result in the same way as Phoenix:
   - Confirm all stages succeeded
   - Confirm one component, watertightness, winding consistency, boundary edges, non-manifold edges, and proxy intersections
   - Open it in the slicer for visual inspection

5. After the sneaker test, decide whether to:
   - Tune frame selection/matting for the actual capture style
   - Change default output size from 100 mm
   - Add optional smoothing or alter decimation
   - Add a stronger final self-intersection/printability gate

6. Commit the AI worker changes only after reviewing them. There are unrelated pre-existing workspace changes (`experiments/post_mesh_isolation.py` and `mesh_isolation.py`) that must remain untouched and should not be bundled accidentally.

## Useful commands for tomorrow

Run tests from Windows PowerShell:

```powershell
wsl.exe -d Ubuntu-24.04 -- /home/ben/aiworker/.venv/bin/python -m pytest "/mnt/c/Users/Ben/Desktop/3d Model Pipeline Worker/aiworker/tests"
```

Run the sneaker/default multi-view job:

```powershell
wsl.exe -d Ubuntu-24.04 -- /home/ben/aiworker/.venv/bin/python "/mnt/c/Users/Ben/Desktop/3d Model Pipeline Worker/aiworker/cli.py" --input "/mnt/c/Users/Ben/Desktop/3d Model Pipeline Worker/IMG_1929.MOV" --preset default --job-dir "/mnt/c/Users/Ben/Desktop/3d Model Pipeline Worker/jobs-ai/phase-b-sneaker"
```

If a model download is ever required again, use `aiworker/setup_env.sh`; its temporary bandwidth cap and cleanup behavior are the Wi-Fi safeguards. Do not manually start multiple simultaneous Hugging Face downloads.
