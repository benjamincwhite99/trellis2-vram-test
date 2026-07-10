import zipfile

import pytest

from aiworker.shared.io_utils import StageError
from aiworker.stages.ingest import _extract_photo_zip


def test_photo_zip_extracts_only_images(tmp_path):
    archive = tmp_path / "photos.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("nested/view.jpg", b"jpg")
        z.writestr("notes.txt", b"ignore")
    out = tmp_path / "out"
    _extract_photo_zip(archive, out)
    assert (out / "nested" / "view.jpg").read_bytes() == b"jpg"
    assert not (out / "notes.txt").exists()


def test_photo_zip_rejects_path_traversal(tmp_path):
    archive = tmp_path / "bad.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("../escape.jpg", b"nope")
    with pytest.raises(StageError) as error:
        _extract_photo_zip(archive, tmp_path / "out")
    assert error.value.code == "A101"
    assert not (tmp_path / "escape.jpg").exists()
