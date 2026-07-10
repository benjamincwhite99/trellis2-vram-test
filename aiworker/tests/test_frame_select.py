import numpy as np
import pytest

imagehash = pytest.importorskip("imagehash")

from aiworker.shared.io_utils import StageError
from aiworker.stages.frame_select import (
    estimate_azimuth_track,
    farthest_point_order,
    select_coverage_pool_core,
)


def _score(sharpness=200.0, phash="0000000000000000", flow_dx=0.0):
    return {
        "sharpness": sharpness,
        "clip_hi": 0.0,
        "phash": phash,
        "flow_dx": flow_dx,
    }


def test_single_photo_is_a_supported_coverage_pool():
    pool, report = select_coverage_pool_core(
        {"p_000000.jpg": _score()}, "photos")
    assert pool == ["p_000000.jpg"]
    assert report["selection_mode"] == "photos"


def test_video_still_requires_four_distinct_views():
    with pytest.raises(StageError) as error:
        select_coverage_pool_core({"f_000001.jpg": _score()}, "video")
    assert error.value.code == "A202"


def test_azimuth_track_detects_motion_and_stationary_capture():
    moving = {f"f{i}": _score(flow_dx=5.0) for i in range(8)}
    az, degenerate = estimate_azimuth_track(list(moving), moving)
    assert not degenerate
    assert az["f7"] > az["f0"]

    still = {f"f{i}": _score(flow_dx=0.1) for i in range(8)}
    _, degenerate = estimate_azimuth_track(list(still), still)
    assert degenerate


def test_farthest_point_order_spreads_choices():
    points = np.array([0.0, 1.0, 9.0, 10.0])
    dist = np.abs(points[:, None] - points[None, :])
    order = farthest_point_order(dist, seed=0)
    assert order[:2] == [0, 3]
