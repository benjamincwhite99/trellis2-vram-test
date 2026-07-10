"""Stage runner: AiCtx, manifest-based resume, StageError A1xx-A5xx handling,
per-stage logs/timings. Mirrors the photogrammetry runner's proven resume
semantics (cached-stage skip with dirty-flag invalidation) without importing it.
"""
import time
import traceback
from pathlib import Path

from .params import JobParams, make_params
from .shared.io_utils import StageError, jread, jwrite
from .stages import frame_select, generate, ingest, matting, postprocess, report

PROGRESS = {
    "ValidateInput": 2, "ExtractVideoFrames": 5, "ScoreFrames": 8,
    "SelectCoveragePool": 3, "MatteViews": 12, "SelectCondViews": 2,
    "GenerateMesh": 55, "RepairMesh": 5, "NormalizeForPrint": 2,
    "ExportSTL": 5, "QualityReport": 1,
}

USER_LABELS = {
    "ValidateInput": "Checking your upload", "ExtractVideoFrames": "Analyzing video",
    "ScoreFrames": "Analyzing video", "SelectCoveragePool": "Choosing views",
    "MatteViews": "Isolating the object", "SelectCondViews": "Choosing views",
    "GenerateMesh": "Generating geometry", "RepairMesh": "Repairing the model",
    "NormalizeForPrint": "Preparing for print", "ExportSTL": "Packaging files",
    "QualityReport": "Packaging files",
}

STAGES = [
    ("ValidateInput", ingest.validate_input),
    ("ExtractVideoFrames", ingest.extract_video_frames),
    ("ScoreFrames", frame_select.score_frames),
    ("SelectCoveragePool", frame_select.select_coverage_pool),
    ("MatteViews", matting.matte_views),
    ("SelectCondViews", frame_select.select_cond_views),
    ("GenerateMesh", generate.generate_mesh),
    ("RepairMesh", postprocess.repair_mesh),
    ("NormalizeForPrint", postprocess.normalize_for_print),
    ("ExportSTL", postprocess.export_stl_gated),
    ("QualityReport", report.quality_report),
]


class AiCtx:
    def __init__(self, job_dir: Path, params: JobParams):
        self.job_dir = Path(job_dir).resolve()   # absolute: every relative-path
                                                 # assumption fixed at the source
        self.params = params.validate()
        self.input_type = None          # "video" | "photos"
        self.video_path = None
        self.metrics = {}               # stage -> metrics dict
        self.timings = {}               # stage -> seconds
        self.stage_status = {}          # stage -> succeeded|failed|skipped|cached
        self.warnings = []
        self.errors = []                # {stage, code, user_message, dev}

    def d(self, *parts) -> Path:
        p = self.job_dir.joinpath(*parts)
        p.mkdir(parents=True, exist_ok=True)
        return p

    def warn(self, msg: str):
        if msg not in self.warnings:
            self.warnings.append(msg)
            print(f"    warning: {msg}")


def run_job(job_dir, params: JobParams, stages=None) -> dict:
    """Run (or resume) a job. `stages` is overridable for the resume tests."""
    ctx = AiCtx(job_dir, params)
    manifests = ctx.d("metadata", "manifests")
    params_path = ctx.job_dir / "metadata" / "params.json"
    previous_params = None
    if params_path.exists():
        try:
            previous_params = jread(params_path)
        except (OSError, ValueError):
            previous_params = None
    jwrite(ctx.job_dir / "metadata" / "params.json", ctx.params.as_dict())
    done_pct, status, error = 0.0, "complete", None
    # A job directory is resumable only for identical parameters. Reusing
    # manifests after changing a seed, preset, target size, etc. silently
    # returns an artifact made with the old settings.
    dirty = previous_params is not None and previous_params != ctx.params.as_dict()
    if dirty:
        print("[resume] parameters changed; rebuilding cached stages")
    t_job = time.time()

    for name, fn in (stages or STAGES):
        if name == "ExtractVideoFrames" and ctx.input_type != "video":
            ctx.stage_status[name] = "skipped"
            continue

        # Manifest-based resume: skip stages whose outputs survive — unless an
        # upstream stage re-ran this run (its outputs supersede the cache).
        mpath = manifests / f"{name}.json"
        if mpath.exists() and not dirty:
            try:
                man = jread(mpath)
            except (OSError, ValueError):
                man = {}
            if (man.get("status") == "succeeded"
                    and man.get("params") == ctx.params.as_dict()
                    and all((ctx.job_dir / o).exists()
                            for o in man.get("outputs", []))):
                ctx.stage_status[name] = "cached"
                ctx.metrics[name] = man.get("metrics", {})
                ctx.timings[name] = man.get("duration_s", 0.0)
                if name == "ValidateInput":
                    ctx.input_type = ctx.metrics[name].get("input_type")
                    v = jread(ctx.job_dir / "metadata" / "validation.json")
                    ctx.video_path = Path(v["video"]) if v.get("video") else None
                done_pct += PROGRESS.get(name, 0)
                print(f"[{done_pct:5.1f}%] {name}: cached, skipping")
                continue

        print(f"[{done_pct:5.1f}%] {name} — {USER_LABELS.get(name, name)} ...")
        t0, attempt, max_attempts = time.time(), 0, 2
        while True:
            try:
                result = fn(ctx) or {}
                break
            except StageError as e:
                attempt += 1
                if e.transient and attempt < max_attempts:
                    print(f"    transient failure ({e.code}), retrying")
                    continue
                result = e
                break
            except Exception:
                result = StageError("A999", "Something went wrong processing your capture.",
                                    dev=traceback.format_exc()[-3000:])
                (ctx.d("logs") / f"{name}.log").open("a").write(f"\n{result.dev}\n")
                break

        ctx.timings[name] = round(time.time() - t0, 1)

        if isinstance(result, StageError):
            ctx.errors.append({"stage": name, "code": result.code,
                               "user_message": result.user_message, "dev": result.dev})
            ctx.stage_status[name] = "failed"
            status, error = "failed", {"stage": name, "code": result.code,
                                       "user_message": result.user_message}
            print(f"    FAILED {name} [{result.code}]: {result.user_message}")
            break

        ctx.stage_status[name] = "succeeded"
        dirty = True
        ctx.metrics[name] = {k: v for k, v in result.items() if k != "outputs"}
        jwrite(mpath, {"stage": name, "status": "succeeded",
                       "params": ctx.params.as_dict(),
                       "outputs": result.get("outputs", []),
                       "metrics": ctx.metrics[name], "duration_s": ctx.timings[name]})
        done_pct += PROGRESS.get(name, 0)
        brief = {k: v for k, v in ctx.metrics[name].items()
                 if not isinstance(v, (dict, list))}
        print(f"[{done_pct:5.1f}%] {name}: done in {ctx.timings[name]}s {brief}")

    if status == "complete" and ctx.warnings:
        status = "complete_with_warnings"
    rep = report.build_quality_report(ctx, status, error)
    jwrite(ctx.job_dir / "reports" / "job.json",
           {"status": status, "error": error,
            "total_wall_s": round(time.time() - t_job, 1)})
    print(f"[100.0%] job {ctx.job_dir.name}: {status}")
    return rep
