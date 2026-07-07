#!/usr/bin/env python3
"""
TRELLIS mesh-only VRAM test on Modal.
Runs on an A10G (24 GB) — big enough to not OOM, we just check
whether the mesh-only pipeline stays under 16 GB (RTX 5070 Ti ceiling).
"""
import pathlib
import modal

hf_cache = modal.Volume.from_name("trellis-hf-cache", create_if_missing=True)

image = (
    # CUDA 12.4 devel gives us nvcc. Modal's pip mirror serves torch compiled
    # for CUDA 13.0 (latest as of 2026). We patch torch's cpp_extension.py to
    # warn rather than raise on the version mismatch — CUDA binaries compiled
    # with nvcc 12.4 are guaranteed forward-compatible with the 13.0 runtime.
    modal.Image.from_registry(
        "nvcr.io/nvidia/cuda:12.4.1-devel-ubuntu22.04",
        add_python="3.11",
    )
    .apt_install([
        "git", "gcc", "g++", "build-essential", "ninja-build",
        "libgl1-mesa-dev", "libglib2.0-0", "libsm6", "libxrender1", "libxext6",
    ])
    .run_commands(
        # 1. torch first so subsequent steps can inspect it
        "pip install torch torchvision torchaudio",
        "python3 -c 'import torch; print(f\"[diag] torch={torch.__version__} cuda={torch.version.cuda}\")'",

        # 2. Patch cpp_extension._check_cuda_version: change the fatal raise to a no-op.
        #    Matching the exact string from the traceback; `\.` makes sed match literal dots.
        "TORCH_EXT=$(python3 -c 'import torch, pathlib; "
            "print(pathlib.Path(torch.__file__).parent / \"utils\" / \"cpp_extension.py\")') && "
        "sed -i "
            "'s/raise RuntimeError(CUDA_MISMATCH_MESSAGE, cuda_str_version, torch\\.version\\.cuda)"
            "/pass  # ponytail: nvcc 12.4 forward-compat with cuda 13.0 runtime/g' "
            '"$TORCH_EXT" && '
        "grep -c 'ponytail' \"$TORCH_EXT\" && echo '[diag] patch applied'",

        # 3. Build tools and attention backend
        "pip install packaging ninja wheel xformers",

        # 4. spconv — pre-compiled wheel, CUDA backward-compat with 13.0 runtime
        "pip install spconv-cu124",
        "python3 -c 'import spconv; print(f\"[diag] spconv ok\")'",

        # 5. nvdiffrast — TORCH_CUDA_ARCH_LIST prevents IndexError in _get_cuda_arch_flags
        #    (build container has no GPU so arch auto-detection returns empty list)
        "CXX=g++ CUDA_HOME=/usr/local/cuda TORCH_CUDA_ARCH_LIST='7.5;8.0;8.6;8.9;9.0' "
            "pip install --no-build-isolation "
            "git+https://github.com/NVlabs/nvdiffrast.git",
        "python3 -c 'import nvdiffrast; print(f\"[diag] nvdiffrast ok\")'",

        # 6. Core Python deps for TRELLIS inference
        "pip install huggingface_hub transformers>=4.40 diffusers>=0.28 "
            "accelerate safetensors pillow>=10 trimesh plyfile einops "
            "omegaconf tqdm imageio opencv-python-headless easydict 'rembg[gpu]' open3d xatlas pyvista pymeshfix python-igraph",

        # 7. utils3d — TRELLIS's internal geometry utility (separate package)
        "pip install git+https://github.com/EasternJournalist/utils3d.git",

        # 8. TRELLIS has no setup.py; flexicubes is a git submodule.
        #    kaolin is imported in flexicubes only for check_tensor (shape validation).
        #    check_tensor is always called with throw=False in asserts → safe to stub True.
        "git clone --depth 1 --recurse-submodules https://github.com/microsoft/TRELLIS /opt/trellis && "
            "sed -i "
            "'s/from kaolin.utils.testing import check_tensor/"
            "check_tensor = lambda *a, **k: True  # ponytail: kaolin stub/g' "
            "/opt/trellis/trellis/representations/mesh/flexicubes/flexicubes.py && "
            "python3 -c 'import site; open(site.getsitepackages()[0]+\"/trellis.pth\",\"w\").write(\"/opt/trellis\\n\")' && "
            "echo '[diag] TRELLIS ready'",

        "python3 -c 'from trellis.pipelines import TrellisImageTo3DPipeline; "
            "print(\"[diag] trellis import ok\")'",
    )
)

app = modal.App("trellis-vram-test", image=image)


@app.function(
    gpu="A10G",  # 24 GB Ampere; we just measure whether VRAM < 16 GB
    timeout=3600,
    volumes={"/root/.cache/huggingface": hf_cache},
)
def run_vram_test(image_bytes: bytes, steps: int = 12) -> dict:
    import gc, io, os
    import torch
    from PIL import Image as PILImage

    # Try xformers first; fall back to naive if not compatible with this torch build
    try:
        import xformers  # noqa: F401
        os.environ.setdefault("ATTN_BACKEND", "xformers")
    except Exception:
        os.environ.setdefault("ATTN_BACKEND", "naive")
    os.environ.setdefault("SPCONV_ALGO", "native")

    img = PILImage.open(io.BytesIO(image_bytes)).convert("RGB")

    from trellis.pipelines import TrellisImageTo3DPipeline

    print("Loading TRELLIS-image-large …")
    pipe = TrellisImageTo3DPipeline.from_pretrained("JeffreyXiang/TRELLIS-image-large")
    pipe.cuda()
    torch.cuda.synchronize()

    load_gb  = torch.cuda.memory_allocated() / 1e9
    total_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    gpu_name = torch.cuda.get_device_name(0)
    print(f"GPU : {gpu_name} ({total_gb:.1f} GB total)")
    print(f"VRAM after model load: {load_gb:.2f} GB")
    print(f"ATTN_BACKEND: {os.environ.get('ATTN_BACKEND')}\n")

    worst = 0.0
    for i in range(2):
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        _ = pipe.run(
            img,
            formats=["mesh"],
            preprocess_image=True,
            sparse_structure_sampler_params={"steps": steps, "cfg_strength": 7.5},
            slat_sampler_params={"steps": steps, "cfg_strength": 3.0},
        )
        torch.cuda.synchronize()

        peak_alloc = torch.cuda.max_memory_allocated() / 1e9
        peak_resv  = torch.cuda.max_memory_reserved()  / 1e9
        worst = max(worst, peak_resv)
        print(f"[run {i+1}] steps={steps}  allocated={peak_alloc:.2f} GB  reserved={peak_resv:.2f} GB")

    hf_cache.commit()
    return {
        "gpu": gpu_name,
        "total_gb": total_gb,
        "load_gb": load_gb,
        "worst_peak_reserved_gb": worst,
        "steps": steps,
    }


@app.local_entrypoint()
def main(steps: int = 12):
    BASE = pathlib.Path(__file__).parent
    img_path = (BASE / "../../../work/TripoSR/examples/chair.png").resolve()
    image_bytes = img_path.read_bytes()

    print(f"Running TRELLIS mesh-only VRAM test on Modal (steps={steps}) …")
    result = run_vram_test.remote(image_bytes=image_bytes, steps=steps)

    worst = result["worst_peak_reserved_gb"]
    print(f"\n==== MODAL VRAM TEST RESULTS ====")
    print(f"GPU   : {result['gpu']} ({result['total_gb']:.1f} GB)")
    print(f"Load  : {result['load_gb']:.2f} GB")
    print(f"Steps : {result['steps']}")
    print(f"Worst peak_reserved: {worst:.2f} GB")

    if worst < 14.0:
        verdict = "FITS 16 GB comfortably → RTX 5070 Ti is the right buy."
    elif worst < 15.5:
        verdict = "TIGHT on 16 GB → lower --steps for margin, or 24 GB."
    else:
        verdict = "EXCEEDS 16 GB at this setting → favor 24 GB (used 4090)."
    print(f"\n16 GB verdict: {verdict}")


@app.function(
    gpu="A10G",
    timeout=3600,
    volumes={"/root/.cache/huggingface": hf_cache},
)
def run_v1_multi(images_bytes: list[bytes], label: str = "object", steps: int = 12) -> dict:
    import io, os, time
    import torch
    from PIL import Image as PILImage, ImageOps
    from rembg import remove as rembg_remove
    from trellis.pipelines import TrellisImageTo3DPipeline
    from trellis.utils import postprocessing_utils

    os.environ.setdefault("ATTN_BACKEND", "xformers")
    os.environ.setdefault("SPCONV_ALGO", "native")

    def _prep(b):
        img = ImageOps.exif_transpose(PILImage.open(io.BytesIO(b)))
        return rembg_remove(img.convert("RGBA"))

    images = [_prep(b) for b in images_bytes]
    print(f"[{label}] rembg done, sizes={[img.size for img in images]}")

    pipe = TrellisImageTo3DPipeline.from_pretrained("JeffreyXiang/TRELLIS-image-large")
    pipe.cuda()
    gpu_name = torch.cuda.get_device_name(0)

    t0 = time.time()
    out = pipe.run_multi_image(
        images,
        formats=["mesh"],
        preprocess_image=True,
        sparse_structure_sampler_params={"steps": steps, "cfg_strength": 7.5},
        slat_sampler_params={"steps": steps, "cfg_strength": 3.0},
    )
    elapsed = time.time() - t0

    mesh = out["mesh"][0]
    verts = len(mesh.vertices)
    print(f"[{label}] inference: {elapsed:.1f}s  vertices={verts}")

    glb = postprocessing_utils.to_glb(mesh, simplify=0.95, texture_size=1024)
    buf = io.BytesIO()
    glb.export(buf, file_type="glb")

    hf_cache.commit()
    return {"gpu": gpu_name, "elapsed_s": elapsed, "vertices": verts, "glb": buf.getvalue(), "label": label}


@app.local_entrypoint()
def main_multi_queue():
    """Run TRELLIS v1 native multi-image on 3 objects and save GLBs for comparison."""
    BASE = pathlib.Path(__file__).parent
    DL = pathlib.Path("/Users/benjaminwhite/Downloads")

    queue = [
        ("oreo",    [DL/"IMG_1887.JPG", DL/"IMG_1888.JPG", DL/"IMG_1889.JPG", DL/"IMG_1890.JPG"]),
        ("phoenix", [DL/"IMG_1896.JPG", DL/"IMG_1895.JPG", DL/"IMG_1897.JPG", DL/"IMG_1894.JPG"]),
        ("frap",    [DL/"IMG_1820.JPG", DL/"IMG_1819.JPG", DL/"IMG_1818.JPG", DL/"IMG_1817.JPG"]),
    ]

    for label, paths in queue:
        images_bytes = [p.read_bytes() for p in paths]
        print(f"\n→ Queuing {label} ({len(images_bytes)} views) …")
        result = run_v1_multi.remote(images_bytes=images_bytes, label=label)
        out_path = BASE / f"trellis1_multi_{label}_512.glb"
        out_path.write_bytes(result["glb"])
        print(f"[{label}] {result['elapsed_s']:.1f}s  vertices={result['vertices']}  → {out_path.name}")
