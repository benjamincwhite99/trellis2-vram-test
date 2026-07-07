#!/usr/bin/env python3
"""
Geometry-only TRELLIS VRAM benchmark.

Measures PEAK GPU memory for MESH-ONLY (no texture) inference, so you can
confirm a 16 GB card (RTX 5070 Ti) is enough before you buy.

Targets the original microsoft/TRELLIS image-to-3D pipeline
(HF: JeffreyXiang/TRELLIS-image-large). If you run TRELLIS.2 or a fork, only
edit run_mesh_only() to match its README -- the measurement wrapper is the same.

Setup on the cloud pod (see VRAM_TEST_RUNBOOK.md):
    git clone https://github.com/microsoft/TRELLIS && cd TRELLIS
    . ./setup.sh --new-env --basic --flash-attn --diffoctreerast --spconv --mipgaussian --nvdiffrast
    # then copy this file in and run it

Usage:
    python3 run_trellis_vram_test.py --image test.jpg --steps 12
    python3 run_trellis_vram_test.py --image test.jpg --steps 25   # push detail/VRAM
"""
import argparse
import gc
import os

# Backend env flags TRELLIS respects; set before importing torch/trellis.
os.environ.setdefault("ATTN_BACKEND", "flash-attn")
os.environ.setdefault("SPCONV_ALGO", "native")

import torch  # noqa: E402


def load_pipeline():
    from trellis.pipelines import TrellisImageTo3DPipeline

    pipe = TrellisImageTo3DPipeline.from_pretrained("JeffreyXiang/TRELLIS-image-large")
    pipe.cuda()
    return pipe


def run_mesh_only(pipe, image, steps):
    """
    formats=["mesh"] tells TRELLIS to decode ONLY the mesh and skip the
    gaussian / radiance-field (appearance/texture) decoders -- the heavy part.
    'steps' controls sampler steps: higher = more detail and more VRAM/time.
    """
    return pipe.run(
        image,
        formats=["mesh"],
        preprocess_image=True,
        sparse_structure_sampler_params={"steps": steps, "cfg_strength": 7.5},
        slat_sampler_params={"steps": steps, "cfg_strength": 3.0},
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True, help="a representative buyer-style photo")
    ap.add_argument("--steps", type=int, default=12, help="sampler steps (detail vs VRAM)")
    ap.add_argument("--runs", type=int, default=2, help="repeat to get a stable peak")
    args = ap.parse_args()

    from PIL import Image

    image = Image.open(args.image).convert("RGB")

    print("Loading TRELLIS (mesh-only path)...")
    pipe = load_pipeline()
    torch.cuda.synchronize()
    load_mem = torch.cuda.memory_allocated()
    print(f"VRAM after model load: {load_mem / 1e9:.2f} GB\n")

    worst_reserved = 0.0
    for i in range(args.runs):
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        _ = run_mesh_only(pipe, image, args.steps)
        torch.cuda.synchronize()

        peak_alloc = torch.cuda.max_memory_allocated() / 1e9
        peak_resv = torch.cuda.max_memory_reserved() / 1e9
        worst_reserved = max(worst_reserved, peak_resv)
        print(
            f"[run {i + 1}] steps={args.steps}  "
            f"peak_allocated={peak_alloc:.2f} GB  peak_reserved={peak_resv:.2f} GB"
        )

    print("\n==== SUMMARY ====")
    print(f"Worst peak_reserved: {worst_reserved:.2f} GB  (this is the number that must fit your card)")
    if worst_reserved < 14.0:
        print("Verdict: FITS 16 GB comfortably -> RTX 5070 Ti is the right buy.")
    elif worst_reserved < 15.5:
        print("Verdict: TIGHT on 16 GB -> works, but lower --steps for margin, or get 24 GB.")
    else:
        print("Verdict: EXCEEDS 16 GB at this setting -> favor a 24 GB card (used 4090).")
    print("\nTip: also run gpu_peak_monitor.py in a second terminal for the true")
    print("device-level peak (it includes the ~0.5-1 GB CUDA context this script omits).")


if __name__ == "__main__":
    main()
