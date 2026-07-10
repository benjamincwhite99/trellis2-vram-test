import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from aiworker.stages.matting import clean_mask, mask_qa


def test_centered_mask_passes():
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[25:75, 30:70] = 255
    assert mask_qa(mask)["ok"]


def test_border_touch_and_tiny_masks_fail():
    border = np.zeros((100, 100), dtype=np.uint8)
    border[:, :30] = 255
    assert any("border_touch" in r for r in mask_qa(border)["reasons"])

    tiny = np.zeros((100, 100), dtype=np.uint8)
    tiny[49:51, 49:51] = 255
    assert any("area_frac" in r for r in mask_qa(tiny)["reasons"])


def test_multi_blob_is_detected_before_cleanup():
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[20:50, 15:45] = 255
    mask[55:80, 60:85] = 255
    assert "multi_blob" in mask_qa(mask)["reasons"]
    cleaned = clean_mask(mask)
    assert mask_qa(cleaned)["blobs"] == 1
