from aiworker.params import make_params
from aiworker.shared.io_utils import jwrite
from aiworker.worker import run_job


def _stages(calls):
    def validate(ctx):
        calls.append("ValidateInput")
        ctx.input_type = "photos"
        jwrite(ctx.job_dir / "metadata" / "validation.json",
               {"input_type": "photos", "photos": []})
        return {"outputs": ["metadata/validation.json"], "input_type": "photos"}

    def work(ctx):
        calls.append("Work")
        out = ctx.job_dir / "artifact.txt"
        out.write_text(str(ctx.params.seed))
        return {"outputs": ["artifact.txt"], "seed": ctx.params.seed}

    return [("ValidateInput", validate), ("Work", work)]


def test_identical_params_resume_from_manifests(tmp_path):
    calls = []
    params = make_params("fast")
    run_job(tmp_path, params, stages=_stages(calls))
    assert calls == ["ValidateInput", "Work"]

    calls.clear()
    report = run_job(tmp_path, params, stages=_stages(calls))
    assert calls == []
    assert report["stage_status"] == {
        "ValidateInput": "cached",
        "Work": "cached",
    }


def test_changed_params_invalidate_all_manifests(tmp_path):
    calls = []
    run_job(tmp_path, make_params("fast", seed=42), stages=_stages(calls))
    calls.clear()
    run_job(tmp_path, make_params("fast", seed=43), stages=_stages(calls))
    assert calls == ["ValidateInput", "Work"]
    assert (tmp_path / "artifact.txt").read_text() == "43"


def test_corrupt_manifest_is_rebuilt(tmp_path):
    calls = []
    params = make_params("fast")
    run_job(tmp_path, params, stages=_stages(calls))
    (tmp_path / "metadata" / "manifests" / "ValidateInput.json").write_text("{")
    calls.clear()
    run_job(tmp_path, params, stages=_stages(calls))
    assert calls == ["ValidateInput", "Work"]
