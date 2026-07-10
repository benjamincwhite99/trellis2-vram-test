"""TRELLIS.2-4B multi-view backend (v1 backend, locked decision 2026-07-07).

Model loads once per process and stays warm across jobs (class-level cache).
Single-image jobs go through the same run_multi_image path with N=1 — with
stochastic injection and one view, every step conditions on that view, which
is exactly the un-injected behavior, so there is one code path to validate.

Env contract (set here before torch/trellis import):
  ATTN_BACKEND=xformers                       (skip flash-attn)
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
"""
import os
import sys
import time
from pathlib import Path

import numpy as np

from .base import Backend, BackendOOM, BackendParams, BackendResult
from .trellis2_patches import _add_multi_image, _patch_trellis2, trellis2_root


class Trellis2MultiViewBackend(Backend):
    name = "trellis2_mv"

    _pipe = None            # class-level: one warm model per process
    _model_dir = None
    _gpu_name = None

    # ---------------------------------------------------------------- load
    @classmethod
    def _load(cls):
        if cls._pipe is not None:
            return
        os.environ.setdefault("ATTN_BACKEND", "xformers")
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

        root = str(trellis2_root())
        if root not in sys.path:            # belt+braces beside the .pth file
            sys.path.insert(0, root)

        import torch
        from huggingface_hub import snapshot_download

        t0 = time.time()
        cls._model_dir = snapshot_download("microsoft/TRELLIS.2-4B")
        _patch_trellis2(cls._model_dir)

        from trellis2.pipelines import Trellis2ImageTo3DPipeline
        _add_multi_image(Trellis2ImageTo3DPipeline)

        pipe = Trellis2ImageTo3DPipeline.from_pretrained(cls._model_dir)
        pipe.cuda()
        cls._pipe = pipe
        cls._gpu_name = torch.cuda.get_device_name(0)
        print(f"[trellis2_mv] loaded in {time.time() - t0:.1f}s on {cls._gpu_name} "
              f"low_vram={pipe.low_vram}")

    # ------------------------------------------------------------ generate
    def generate(self, views: list, params: BackendParams) -> BackendResult:
        import torch
        try:
            self._load()
        except torch.cuda.OutOfMemoryError as e:
            torch.cuda.empty_cache()
            raise BackendOOM(f"model load: {e}") from e
        from PIL import Image
        import o_voxel.postprocess

        timings = {}
        t0 = time.time()
        # Full-res RGBA in; TRELLIS's own preprocess_image does the canonical
        # crop/center/premultiply per view (never pre-thumbnail — that leaves
        # the object un-centered).
        images = [Image.open(p).convert("RGBA") for p in views]
        timings["load_views_s"] = round(time.time() - t0, 2)

        t0 = time.time()
        try:
            out = self._pipe.run_multi_image(
                images,
                pipeline_type=params.pipeline_type,
                seed=params.seed,
                ss_mode=params.ss_mode,
                slat_mode=params.slat_mode,
                sparse_structure_sampler_params={"steps": params.ss_steps},
                shape_slat_sampler_params={"steps": params.slat_steps},
                preprocess_image=True,
                include_texture=False,
            )
        except torch.cuda.OutOfMemoryError as e:
            torch.cuda.empty_cache()
            raise BackendOOM(str(e)) from e
        timings["inference_s"] = round(time.time() - t0, 1)

        mesh = out[0]
        raw_vertex_count = int(len(mesh.vertices))

        # Proven export path: o_voxel remesh+decimate via to_glb, then strip
        # the material — geometry only leaves this function.
        t0 = time.time()
        try:
            mesh.simplify(16_777_216)
            glb_scene = o_voxel.postprocess.to_glb(
                vertices=mesh.vertices, faces=mesh.faces, attr_volume=mesh.attrs,
                coords=mesh.coords, attr_layout=mesh.layout, voxel_size=mesh.voxel_size,
                aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
                decimation_target=params.decimation_target, texture_size=1024,
                remesh=True, remesh_band=1, remesh_project=0,
            )
        except torch.cuda.OutOfMemoryError as e:
            torch.cuda.empty_cache()
            raise BackendOOM(str(e)) from e
        timings["decode_export_s"] = round(time.time() - t0, 1)

        vertices, faces = _strip_to_geometry(glb_scene)
        torch.cuda.empty_cache()

        return BackendResult(
            vertices=vertices, faces=faces, raw_vertex_count=raw_vertex_count,
            timings=timings,
            info={"backend": self.name, "gpu": self._gpu_name,
                  "model": "microsoft/TRELLIS.2-4B", "model_dir": str(self._model_dir),
                  "low_vram": bool(self._pipe.low_vram),
                  "attn_backend": os.environ.get("ATTN_BACKEND"),
                  "n_views": len(views),
                  "pipeline_type": params.pipeline_type,
                  "ss_mode": params.ss_mode, "slat_mode": params.slat_mode,
                  "ss_steps": params.ss_steps, "slat_steps": params.slat_steps,
                  "seed": params.seed},
        )


def _strip_to_geometry(scene) -> tuple:
    """to_glb returns a trimesh Scene with one textured mesh; take the
    geometry, drop the material entirely."""
    import trimesh
    if isinstance(scene, trimesh.Trimesh):
        geoms = [scene]
    else:
        geoms = list(scene.geometry.values())
    if not geoms:
        raise RuntimeError("backend produced an empty scene")
    if len(geoms) == 1:
        g = geoms[0]
        return np.asarray(g.vertices, dtype=np.float64), np.asarray(g.faces, dtype=np.int64)
    combined = trimesh.util.concatenate(geoms)
    return (np.asarray(combined.vertices, dtype=np.float64),
            np.asarray(combined.faces, dtype=np.int64))
