import numpy as np
import pytest

trimesh = pytest.importorskip("trimesh")

from aiworker.stages.postprocess import (
    export_gate,
    keep_largest_component,
    print_transform,
)


def test_print_transform_scales_and_places_mesh():
    mesh = trimesh.creation.box(extents=[2.0, 4.0, 1.0])
    record = print_transform(mesh, 100.0)
    assert max(mesh.extents) == pytest.approx(100.0)
    assert mesh.bounds[0, 2] == pytest.approx(0.0)
    assert mesh.centroid[:2] == pytest.approx([0.0, 0.0])
    assert record["orientation"] == "as-generated"


def test_print_transform_rejects_zero_extent():
    mesh = trimesh.Trimesh(vertices=np.zeros((3, 3)),
                           faces=np.array([[0, 1, 2]]), process=False)
    with pytest.raises(ValueError):
        print_transform(mesh, 100.0)


def test_export_gate_accepts_watertight_box():
    mesh, report = export_gate(trimesh.creation.box())
    assert mesh is not None
    assert mesh.is_watertight
    assert report["degenerate_faces_removed"] == 0


def test_component_filter_welds_duplicate_seam_vertices():
    box = trimesh.creation.box()
    triangles = np.asarray(box.triangles)
    # Give every triangle private vertex indices, as some PLY exporters do at
    # remeshing seams. Geometrically this is still one box.
    seam_mesh = trimesh.Trimesh(
        vertices=triangles.reshape(-1, 3),
        faces=np.arange(triangles.size // 3).reshape(-1, 3),
        process=False,
    )
    kept, components = keep_largest_component(seam_mesh)
    assert components == 1
    assert len(kept.faces) == len(box.faces)
    assert kept.is_watertight
