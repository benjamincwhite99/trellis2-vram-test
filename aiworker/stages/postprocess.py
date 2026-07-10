"""Stages 8-10 — RepairMesh, NormalizeForPrint, ExportSTL (fail-closed).

Repair ladder / print transform / printability / STL gate are lifted from the
photogrammetry worker (minus the support-plane RANSAC — no fused cloud here;
orientation is "as-generated" in v1). Taubin default is 0 iterations: O-Voxel
meshes are already smooth and smoothing eats detail (smooth_iters exposed for
A/B). Pure cores + thin ctx wrappers so gates are unit-testable without a GPU.
"""
import numpy as np

from ..shared.io_utils import StageError, jwrite
from ..shared.mesh_metrics import mesh_quality


def _record_quality(ctx, stage: str, m, **kw):
    """Record-only: a metric bug must never cost a paid run."""
    try:
        return mesh_quality(m, **kw)
    except Exception as e:
        (ctx.d("logs") / f"{stage}.log").open("a").write(f"\nmesh metrics failed: {e}\n")
        return None


# --------------------------------------------------------------------------- #
# Pure cores
# --------------------------------------------------------------------------- #

def keep_largest_component(m):
    """Largest connected component by face area, via face-index masks (never
    materializes per-component Trimesh objects — the measured OOM lesson from
    the photogrammetry worker)."""
    import trimesh
    # O-Voxel's exported PLY can repeat identical coordinates at remeshing
    # seams. Face adjacency is index-based, so without welding those duplicates
    # one coherent surface looks like thousands of tiny components and the
    # "largest" filter destroys nearly the entire model.
    m.merge_vertices()
    parts = trimesh.graph.connected_components(m.face_adjacency, min_len=1,
                                               nodes=np.arange(len(m.faces)))
    if len(parts) <= 1:
        return m, 1
    areas = np.array([m.area_faces[p].sum() for p in parts])
    mask = np.zeros(len(m.faces), dtype=bool)
    mask[parts[int(np.argmax(areas))]] = True
    m.update_faces(mask)
    m.remove_unreferenced_vertices()
    return m, len(parts)


def repair_ladder(m, log=None):
    """trimesh fill_holes -> guarded pymeshfix (accept only if area >= 0.80x
    and faces >= 0.5x) -> fix_normals. Returns the (possibly replaced) mesh."""
    import trimesh
    if not m.is_watertight:
        trimesh.repair.fill_holes(m)
    if not m.is_watertight:
        try:
            import pymeshfix
            mf = pymeshfix.MeshFix(m.vertices.copy(), m.faces.copy())
            mf.repair()
            # pymeshfix is pinned (0.18.1): .points/.faces is its only array API
            m2 = trimesh.Trimesh(mf.points, mf.faces)
            if m2.area >= 0.80 * m.area and len(m2.faces) >= 0.5 * len(m.faces):
                m = m2
        except Exception as e:
            if log is not None:
                open(log, "a").write(f"\nmeshfix failed: {e}\n")
    trimesh.repair.fix_normals(m)
    return m


def print_transform(m, target_size_mm: float) -> dict:
    """Slicer-ready placement, minus the support-plane RANSAC branch (no fused
    cloud in the AI worker): orientation as-generated, longest dim ->
    target_size_mm, centered XY, base at z=0. Mutates m."""
    longest = float(max(m.extents))
    if not np.isfinite(longest) or longest <= 0:
        raise ValueError("mesh has zero or non-finite extent")
    scale = float(target_size_mm) / longest
    m.apply_scale(scale)
    lo, hi = m.bounds
    m.apply_translation([-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2]])
    return {"orientation": "as-generated", "scale_to_mm": scale,
            "target_size_mm": float(target_size_mm),
            "dims_mm": [round(float(x), 2) for x in m.extents]}


def printability(m) -> dict:
    """Slicer-facing verification beyond is_watertight (which misses
    self-intersections and stray shells). Exact check only <=150k tris."""
    rep = {"watertight": bool(m.is_watertight),
           "winding_consistent": bool(m.is_winding_consistent),
           "components": int(m.body_count),
           "volume_mm3": round(float(m.volume), 1)}
    if len(m.faces) <= 150_000:
        try:
            import open3d as o3d
            o = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(m.vertices),
                                          o3d.utility.Vector3iVector(m.faces))
            rep["self_intersecting"] = bool(o.is_self_intersecting())
        except Exception:
            rep["self_intersecting"] = "unchecked"
    else:
        rep["self_intersecting"] = "unchecked"
    return rep


def decimate_to(m, target_faces: int):
    """Quadric decimation to the face budget (only used when the backend
    overshot). open3d path, matching the vendored metrics module."""
    if len(m.faces) <= target_faces:
        return m, False
    import open3d as o3d
    import trimesh
    o = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(m.vertices),
                                  o3d.utility.Vector3iVector(m.faces))
    o = o.simplify_quadric_decimation(int(target_faces))
    return trimesh.Trimesh(np.asarray(o.vertices), np.asarray(o.triangles),
                           process=False), True


def export_gate(m) -> tuple:
    """Fail-closed STL gate core: degenerate/duplicate drop -> repair ladder ->
    hard watertight+winding gate. Returns (mesh or None, report)."""
    faces_before = len(m.faces)
    m.update_faces(m.nondegenerate_faces())
    m.update_faces(m.unique_faces())
    m.remove_unreferenced_vertices()
    report = {"degenerate_faces_removed": int(faces_before - len(m.faces))}
    m = repair_ladder(m)
    if not (m.is_watertight and m.is_winding_consistent):
        report.update({"watertight": bool(m.is_watertight),
                       "winding_consistent": bool(m.is_winding_consistent)})
        return None, report
    return m, report


# --------------------------------------------------------------------------- #
# Stage wrappers
# --------------------------------------------------------------------------- #

def repair_mesh(ctx):
    import trimesh
    m = trimesh.load(ctx.job_dir / "mesh" / "generated.ply", process=False)
    watertight_before = bool(m.is_watertight)
    m, n_components = keep_largest_component(m)
    m = repair_ladder(m, log=ctx.d("logs") / "RepairMesh.log")
    smooth_iters = ctx.params.smooth_iters
    if smooth_iters > 0:
        trimesh.smoothing.filter_taubin(m, lamb=0.5, nu=0.53, iterations=smooth_iters)
        trimesh.repair.fix_normals(m)
    m.export(ctx.job_dir / "mesh" / "repaired.ply")
    mq = _record_quality(ctx, "RepairMesh", m)
    jwrite(ctx.job_dir / "mesh" / "repair_report.json",
           {"watertight_before": watertight_before,
            "watertight_after": bool(m.is_watertight),
            "components_before": n_components, "smooth_iters": smooth_iters})
    return {"outputs": ["mesh/repaired.ply", "mesh/repair_report.json"],
            "watertight_before": watertight_before,
            "watertight_after": bool(m.is_watertight),
            "components_before": n_components, "smooth_iters": smooth_iters,
            **({"mesh_quality": mq} if mq else {})}


def normalize_for_print(ctx):
    import trimesh
    m = trimesh.load(ctx.job_dir / "mesh" / "repaired.ply", process=False)
    rec = print_transform(m, ctx.params.target_size_mm)
    m.export(ctx.job_dir / "mesh" / "print.ply")
    # TODO(Phase C): trimesh.poses.compute_stable_poses record-only -> opt-in.
    return {"outputs": ["mesh/print.ply"], **rec}


def export_stl_gated(ctx):
    import trimesh
    exports = ctx.d("exports")
    m = trimesh.load(ctx.job_dir / "mesh" / "print.ply", process=False)

    m, decimated = decimate_to(m, ctx.params.decimation_target)
    gated, report = export_gate(m)
    if gated is None:
        raise StageError("A501", "The final model failed printability checks — we never "
                         "ship a broken STL. Try more views or a cleaner background.",
                         dev=str(report))
    m = gated
    # Decimation/repair nudge bounds slightly: re-snap center-XY / z=0.
    lo, hi = m.bounds
    m.apply_translation([-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2]])

    report["pre_decimated"] = decimated
    report.update(printability(m))
    mq = _record_quality(ctx, "ExportSTL", m, plane=[0.0, 0.0, 1.0, 0.0],
                         check_self_intersections=True)
    if mq:
        report["mesh_quality"] = mq
    m.export(exports / "model.stl")   # trimesh STL export is binary
    jwrite(exports / "export_manifest.json", report)
    return {"outputs": ["exports/model.stl", "exports/export_manifest.json"], **report}
