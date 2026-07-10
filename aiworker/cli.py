"""aiworker entrypoint.

    python aiworker/cli.py --input <video|photo|photos-dir|zip>
        [--preset fast|default|quality] [--backend trellis2_mv]
        [--n-cond 8] [--seed 42] [--target-size-mm 100]
        [--job-dir jobs-ai/<id>]

Resumable: re-running with the same --job-dir skips cached stages.
Runs inside WSL (GPU); see aiworker/README.md for the invocation recipe.
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

# Bootstrap so `python aiworker/cli.py` works without installation.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from aiworker.params import BACKENDS, PRESETS, make_params           # noqa: E402
from aiworker.worker import run_job                                  # noqa: E402


def _source_fingerprint(input_path: Path) -> dict:
    if input_path.is_dir():
        files = [
            {
                "path": str(p.relative_to(input_path)).replace("\\", "/"),
                "size": p.stat().st_size,
                "mtime_ns": p.stat().st_mtime_ns,
            }
            for p in sorted(input_path.rglob("*"))
            if p.is_file()
        ]
        return {"source": str(input_path), "type": "directory", "files": files}
    stat = input_path.stat()
    return {
        "source": str(input_path),
        "type": "file",
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }


def _stage_input(input_path: Path, job_dir: Path) -> None:
    """Copy the upload into raw/ (file, zip, or directory of photos)."""
    raw = job_dir / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    source_manifest = job_dir / "metadata" / "source.json"
    fingerprint = _source_fingerprint(input_path)
    if any(raw.iterdir()):
        if source_manifest.exists():
            previous = json.loads(source_manifest.read_text())
            if previous != fingerprint:
                raise ValueError(
                    "this job directory belongs to a different or modified input; "
                    "choose a new --job-dir")
        else:
            source_manifest.parent.mkdir(parents=True, exist_ok=True)
            source_manifest.write_text(json.dumps(fingerprint, indent=2))
        return  # resuming an existing job — raw/ already staged
    if input_path.is_dir():
        for f in sorted(input_path.rglob("*")):
            if f.is_file():
                dst = raw / f.relative_to(input_path)
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, dst)
    else:
        shutil.copy2(input_path, raw / input_path.name)
    source_manifest.parent.mkdir(parents=True, exist_ok=True)
    source_manifest.write_text(json.dumps(fingerprint, indent=2))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Geometry-only AI reconstruction worker")
    ap.add_argument("--input", required=True, help="video, photo, photo dir, or zip")
    ap.add_argument("--preset", default="default", choices=sorted(PRESETS))
    ap.add_argument("--backend", default=None, choices=list(BACKENDS))
    ap.add_argument("--n-cond", type=int, default=None, help="conditioning views (4-16)")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--target-size-mm", type=float, default=None)
    ap.add_argument("--job-dir", default=None, help="default: jobs-ai/<timestamp>-<name>")
    # Expert overrides (Phase C sweeps via eval/run_ai_eval.py)
    ap.add_argument("--pipeline-type", default=None)
    ap.add_argument("--ss-steps", type=int, default=None)
    ap.add_argument("--slat-steps", type=int, default=None)
    ap.add_argument("--slat-mode", default=None)
    ap.add_argument("--smooth-iters", type=int, default=None)
    ap.add_argument("--decimation-target", type=int, default=None)
    a = ap.parse_args(argv)

    src = Path(a.input).expanduser().resolve()
    if not src.exists():
        print(f"input not found: {src}", file=sys.stderr)
        return 2

    params = make_params(
        a.preset, backend=a.backend, n_cond=a.n_cond, seed=a.seed,
        target_size_mm=a.target_size_mm, pipeline_type=a.pipeline_type,
        ss_steps=a.ss_steps, slat_steps=a.slat_steps, slat_mode=a.slat_mode,
        smooth_iters=a.smooth_iters, decimation_target=a.decimation_target)

    job_dir = Path(a.job_dir) if a.job_dir else \
        Path("jobs-ai") / f"{time.strftime('%Y%m%d-%H%M%S')}-{src.stem[:24]}"
    job_dir = job_dir.resolve()
    try:
        _stage_input(src, job_dir)
    except (OSError, ValueError) as e:
        print(f"could not stage input: {e}", file=sys.stderr)
        return 2

    rep = run_job(job_dir, params)
    ok = rep["status"] in ("complete", "complete_with_warnings")
    stl = job_dir / "exports" / "model.stl"
    if ok and stl.exists():
        print(f"STL: {stl}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
