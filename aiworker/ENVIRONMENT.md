# aiworker Phase 0 — environment build log

Target: RTX 5070 Ti 16GB (Blackwell, sm_120), WSL2 Ubuntu 24.04, ~40GB WSL RAM.
Isolated venv at `~/aiworker/.venv` (Python 3.11) — fully separate from the
photogrammetry venv at `~/photo3d-pipeline/.venv`.

Build script: [setup_env.sh](setup_env.sh) — idempotent, stamped steps, resumable.

## Build chain (order matters)

Adapted from the validated Modal chain (`trellis2-vram-test/modal_vram_test_t2.py`):

| # | Step | Notes |
|---|---|---|
| 1 | torch 2.12.1 + torchvision 0.27.1, cu132 index | the box's known-good sm_120 pair (same as the SAM2 stack) |
| 2 | xformers | `ATTN_BACKEND=xformers` — skips the flash-attn compile fight |
| 3 | python deps | `requirements-aiworker.txt` (TRELLIS.2 `setup.sh --basic` set + aiworker stage deps) |
| 4 | utils3d @ `9a4eb15e` | TRELLIS.2's own pin |
| 5 | nvdiffrast v0.4.0 | `TORCH_CUDA_ARCH_LIST=12.0`, `--no-build-isolation` |
| 6 | nvdiffrec (JeffreyXiang `renderutils` fork) | " |
| 7 | CuMesh | " |
| 8 | FlexGEMM | before o-voxel (o-voxel links against it) |
| 9 | TRELLIS.2 clone → `~/aiworker/trellis2` | registered via site-packages `trellis2.pth` |
| 10 | o-voxel (inside the TRELLIS.2 repo) | last of the 5 CUDA extensions |
| 11 | rembg + `birefnet-general` session pre-download | BiRefNet upgrade; briaai/RMBG-2.0 is gated |
| 12 | HF auth check → `microsoft/TRELLIS.2-4B` snapshot | DINOv3 (`facebook/dinov3-vitl16-pretrain-lvd1689m`) is gated — needs `huggingface-cli login` |
| 13 | smoke: single PNG → `pipe.run(...)` 512 → vertex count | Phase 0 DoD |

The 3 TRELLIS.2 runtime patches (DINOv3 `model.model.layer` fix, BiRefNet
stub, pipeline.json dinov3 name) are applied programmatically at backend load
by `aiworker/backends/trellis2_patches.py` — checked in, never manual edits.

## sm_120 risk log

- Primary mitigation: pinned commits from the proven Modal chain + xformers backend.
- If an extension refuses sm_120: `TORCH_CUDA_ARCH_LIST="12.0+PTX" FORCE_STEP=<step> bash aiworker/setup_env.sh`, then check the project's upstream issues.
- nvcc here is CUDA 13.3 vs torch's cu132 runtime — same major version, so
  torch's cpp_extension version check passes (the Modal chain needed a patch
  only because nvcc 12.4 met a cu130 torch).

## Build results

- [x] preflight
- [x] venv + torch + source-built xformers
- [x] 5 CUDA extension builds (nvdiffrast, nvdiffrec, CuMesh, FlexGEMM, o-voxel)
- [x] rembg birefnet-general cached; CUDAExecutionProvider verified
- [x] HF auth + TRELLIS.2-4B + gated DINOv3 snapshots
- [x] smoke run: 512, 562,958 vertices, 55.2s inference, 2.65 GiB peak VRAM

Completed 2026-07-09 on the local RTX 5070 Ti. CPU gate suite: 19/19 passing.
Full Phase A fast-preset run also passed: one phoenix frame to a watertight,
winding-consistent 100 mm binary STL in 145.8s wall time. Final export:
182,426 triangles, 91,005 vertices, one component, zero boundary/non-manifold
edges, and zero self-intersections on the 150k proxy.

Exact source commits:

- TRELLIS.2: `75fbf0183001ed9876c8dbb35de6b68552ee08bd`
- CuMesh: `12289e1062f0603f2f0d0771b02e1395d247f26f`
- FlexGEMM: `6dd94a859c26ee8246888502eada3dd8ad85532e`

Local compatibility findings are automated in `setup_env.sh`: source-build
xformers when no matching cu132 wheel exists; add WSL's CUDA driver library
path for nvdiffrec; and exact-match patch one Torch header expression that
CUDA 13.3 nvcc misparses. Hugging Face snapshots disable Xet, use one HTTP
worker, and temporarily cap WSL to 40 Mbit/s because uncapped parallel model
downloads repeatedly wedged this workstation's Wi-Fi driver.

## Pinned versions

Appended automatically by `setup_env.sh` (`pip freeze`) after a successful build.

## Pinned versions (2026-07-09T00:43:52-04:00)

```
accelerate==1.14.0
addict==2.4.0
annotated-doc==0.0.4
annotated-types==0.7.0
anyio==4.14.1
asttokens==3.0.1
attrs==26.1.0
blinker==1.9.0
certifi==2026.6.17
charset-normalizer==3.4.9
click==8.4.2
comm==0.2.3
ConfigArgParse==1.7.5
contourpy==1.3.3
cuda-bindings==13.0.3
cuda-pathfinder==1.2.2
cuda-toolkit==13.2.1
cumesh @ file:///home/ben/aiworker/src/cumesh
cycler==0.12.1
dash==4.4.0
decorator==5.3.1
easydict==1.13
einops==0.8.2
executing==2.2.1
fastjsonschema==2.21.2
filelock==3.29.0
Flask==3.1.3
flatbuffers==25.12.19
flex_gemm @ file:///home/ben/aiworker/src/flexgemm
fonttools==4.63.0
fsspec==2026.4.0
glcontext==3.0.0
h11==0.16.0
hf-xet==1.5.1
httpcore==1.0.9
httpx==0.28.1
huggingface_hub==1.22.0
idna==3.18
ImageHash==4.3.2
ImageIO==2.37.3
imageio-ffmpeg==0.6.0
importlib_metadata==9.0.0
iniconfig==2.3.0
ipython==9.15.0
ipython_pygments_lexers==1.1.1
ipywidgets==8.1.8
itsdangerous==2.2.0
janus==2.0.0
jedi==0.20.0
Jinja2==3.1.6
joblib==1.5.3
jsonschema==4.26.0
jsonschema-specifications==2025.9.1
jupyter_core==5.9.1
jupyterlab_widgets==3.0.16
kiwisolver==1.5.0
kornia==0.8.3
kornia_rs==0.1.14
lazy-loader==0.5
llvmlite==0.48.0
lpips==0.1.4
markdown-it-py==4.2.0
MarkupSafe==3.0.3
matplotlib==3.11.0
matplotlib-inline==0.2.2
mdurl==0.1.2
moderngl==5.12.0
mpmath==1.3.0
narwhals==2.23.0
nbformat==5.10.4
nest-asyncio==1.6.0
networkx==3.6.1
ninja==1.13.0
numba==0.66.0
numpy==2.4.4
nvdiffrast @ file:///home/ben/aiworker/src/nvdiffrast
nvdiffrec_render @ file:///home/ben/aiworker/src/nvdiffrec
nvidia-cublas==13.4.0.1
nvidia-cuda-cupti==13.2.75
nvidia-cuda-nvrtc==13.2.78
nvidia-cuda-runtime==13.2.75
nvidia-cudnn-cu13==9.20.0.48
nvidia-cufft==12.2.0.46
nvidia-cufile==1.17.1.22
nvidia-curand==10.4.2.55
nvidia-cusolver==12.2.0.1
nvidia-cusparse==12.7.10.1
nvidia-cusparselt-cu13==0.8.1
nvidia-nccl-cu13==2.29.7
nvidia-nvjitlink==13.2.78
nvidia-nvshmem-cu13==3.4.5
nvidia-nvtx==13.2.75
o_voxel @ file:///home/ben/aiworker/trellis2/o-voxel
onnxruntime==1.27.0
onnxruntime-gpu==1.27.0
open3d==0.19.0
opencv-python-headless==5.0.0.93
packaging==26.2
pandas==3.0.3
parso==0.8.7
pexpect==4.9.0
pillow==12.2.0
pillow_heif==1.4.0
platformdirs==4.10.0
plotly==6.8.0
pluggy==1.6.0
plyfile==1.1.4
pooch==1.9.0
prompt_toolkit==3.0.52
protobuf==7.35.1
psutil==7.2.2
ptyprocess==0.7.0
pure_eval==0.2.3
pydantic==2.13.4
pydantic_core==2.46.4
Pygments==2.20.0
PyMatting==1.1.15
pymeshfix==0.18.1
pyparsing==3.3.2
pyquaternion==0.9.9
pytest==9.1.1
python-dateutil==2.9.0.post0
PyWavelets==1.9.0
PyYAML==6.0.3
referencing==0.37.0
regex==2026.6.28
rembg==2.0.76
requests==2.34.2
retrying==1.4.2
rich==15.0.0
rpds-py==2026.6.3
safetensors==0.8.0
scikit-image==0.26.0
scikit-learn==1.9.0
scipy==1.17.1
shellingham==1.5.4
six==1.17.0
stack-data==0.6.3
sympy==1.14.0
threadpoolctl==3.6.0
tifffile==2026.3.3
timm==1.0.27
tokenizers==0.22.2
torch==2.12.1+cu132
torchvision==0.27.1+cu132
tqdm==4.68.4
traitlets==5.15.1
transformers==5.13.0
trimesh==4.12.2
triton==3.7.1
typer==0.26.8
typing-inspection==0.4.2
typing_extensions==4.15.0
urllib3==2.7.0
utils3d @ git+https://github.com/EasternJournalist/utils3d.git@9a4eb15e4021b67b12c460c7057d642626897ec8
wcwidth==0.8.2
Werkzeug==3.1.8
widgetsnbextension==4.0.15
xformers==0.0.35
zipp==4.1.0
zstandard==0.25.0
```
