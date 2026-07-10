"""Stage 7 — GenerateMesh: backend dispatch + A401/A402 guards.

A401 (OOM): one retry at straight '1024' when a cascade pipeline OOMs
(the quality preset's 1536 decoder is the expected offender).
A402 (degenerate): <10k raw vertices is the conditioning-collapse tripwire
(the documented ss_mode=multidiffusion failure signature).
"""
from dataclasses import replace

from ..backends import get_backend
from ..backends.base import BackendOOM, BackendParams
from ..shared.io_utils import StageError, jread, jwrite

DEGENERATE_RAW_VERTS = 10_000


def generate_mesh(ctx):
    import trimesh

    cond = jread(ctx.job_dir / "metadata" / "cond_views.json")
    views = [ctx.job_dir / f for f in cond["files"]]
    if not views:
        raise StageError("A301", "No conditioning views available.")

    p = ctx.params
    bp = BackendParams(pipeline_type=p.pipeline_type, ss_steps=p.ss_steps,
                       slat_steps=p.slat_steps, ss_mode=p.ss_mode,
                       slat_mode=p.slat_mode, seed=p.seed,
                       decimation_target=p.decimation_target, low_vram=True)
    backend = get_backend(p.backend)

    retried = False
    used_bp = bp
    try:
        result = backend.generate(views, bp)
    except BackendOOM as e:
        if bp.pipeline_type.endswith("_cascade"):
            ctx.warn("Ran out of GPU memory — retrying at the non-cascade 1024 pipeline.")
            retried = True
            used_bp = replace(bp, pipeline_type="1024")
            try:
                result = backend.generate(views, used_bp)
            except BackendOOM as e2:
                raise StageError("A401", "The model ran out of GPU memory even after "
                                 "reducing settings.", dev=str(e2)[-2000:]) from e2
        else:
            raise StageError("A401", "The model ran out of GPU memory.",
                             dev=str(e)[-2000:]) from e

    if result.raw_vertex_count < DEGENERATE_RAW_VERTS:
        raise StageError("A402", "The model produced degenerate geometry from these "
                         "views — try sharper, less occluded views of the object.",
                         dev=f"raw_verts={result.raw_vertex_count} < {DEGENERATE_RAW_VERTS} "
                             "(conditioning-collapse tripwire)")

    mesh_dir = ctx.d("mesh")
    m = trimesh.Trimesh(result.vertices, result.faces, process=False)
    m.export(mesh_dir / "generated.ply")

    jwrite(ctx.job_dir / "metadata" / "backend.json",
           {"params": {"pipeline_type": used_bp.pipeline_type,
                       "requested_pipeline_type": bp.pipeline_type,
                       "ss_steps": used_bp.ss_steps,
                       "slat_steps": used_bp.slat_steps, "ss_mode": used_bp.ss_mode,
                       "slat_mode": used_bp.slat_mode, "seed": used_bp.seed,
                       "decimation_target": used_bp.decimation_target,
                       "oom_retried_at_1024": retried},
            "timings": result.timings, "info": result.info,
            "raw_vertex_count": result.raw_vertex_count,
            "cond_views": cond["files"]})
    return {"outputs": ["mesh/generated.ply", "metadata/backend.json"],
            "raw_verts": result.raw_vertex_count,
            "tris": int(len(m.faces)), "oom_retried": retried,
            **{f"t_{k}": v for k, v in result.timings.items()}}
