"""Phase 0 DoD smoke: single clean image -> rembg -> pipe.run 512 -> vertex count.

    ~/aiworker/.venv/bin/python aiworker/scripts/phase0_smoke.py --image photo.jpg
"""
import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from aiworker.backends.trellis2_patches import (  # noqa: E402
    _add_multi_image, _patch_trellis2, trellis2_root)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--pipeline-type", default="512")
    a = ap.parse_args()

    os.environ.setdefault("ATTN_BACKEND", "xformers")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    root = str(trellis2_root())
    if root not in sys.path:
        sys.path.insert(0, root)

    import torch
    from PIL import Image, ImageOps
    from rembg import new_session, remove
    from huggingface_hub import snapshot_download

    img = ImageOps.exif_transpose(Image.open(a.image))
    img = remove(img.convert("RGBA"), session=new_session("birefnet-general"))
    print(f"[rembg] background removed, size={img.size}")

    model_dir = snapshot_download("microsoft/TRELLIS.2-4B")
    _patch_trellis2(model_dir)
    from trellis2.pipelines import Trellis2ImageTo3DPipeline
    _add_multi_image(Trellis2ImageTo3DPipeline)

    pipe = Trellis2ImageTo3DPipeline.from_pretrained(model_dir)
    pipe.cuda()
    print(f"GPU: {torch.cuda.get_device_name(0)}  low_vram={pipe.low_vram}")

    t0 = time.time()
    out = pipe.run(img, pipeline_type=a.pipeline_type, preprocess_image=True, seed=42)
    mesh = out[0]
    print(f"[smoke] {a.pipeline_type}: {time.time() - t0:.1f}s  "
          f"vertices={len(mesh.vertices)}")
    peak = torch.cuda.max_memory_allocated() / 2**30
    print(f"[smoke] peak VRAM {peak:.2f} GiB — PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
