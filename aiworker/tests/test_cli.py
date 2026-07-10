import json

import pytest

from aiworker.cli import _stage_input


def test_stage_input_rejects_changed_source_on_resume(tmp_path):
    source = tmp_path / "photo.jpg"
    source.write_bytes(b"first")
    job = tmp_path / "job"
    _stage_input(source, job)

    source.write_bytes(b"changed")
    with pytest.raises(ValueError, match="different or modified input"):
        _stage_input(source, job)


def test_stage_input_records_source_manifest(tmp_path):
    source = tmp_path / "photo.jpg"
    source.write_bytes(b"photo")
    job = tmp_path / "job"
    _stage_input(source, job)
    record = json.loads((job / "metadata" / "source.json").read_text())
    assert record["source"] == str(source.resolve())
    assert record["size"] == 5
