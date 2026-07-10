"""N-run variance + A/B for the AI worker (mirrors the repo eval/eval_run.py).

Reuses the repo eval/_common.py metric layer read-only via sys.path
(chamfer_permille, flatten); writes only under aiworker/eval/. Run all N in
one WSL invocation (idle-suspend gotcha).

  ~/aiworker/.venv/bin/python aiworker/eval/run_ai_eval.py \
      --input IMG_1901.MOV --name phoenix-default --preset default -n 3
"""
import argparse
import itertools
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

AIW_EVAL = Path(__file__).resolve().parent
REPO = AIW_EVAL.parents[1]
sys.path.insert(0, str(REPO / "eval"))         # repo metric layer, read-only
from _common import chamfer_permille, flatten  # noqa: E402


def load_metrics(job_dir: Path) -> dict:
    q = json.loads((job_dir / "reports" / "quality.json").read_text())
    return flatten(q.get("metrics", {}))


def run_worker(input_path, job_dir, args, extra):
    py = Path.home() / "aiworker" / ".venv" / "bin" / "python"
    if not py.exists():
        py = Path(sys.executable)
    cmd = [str(py), str(REPO / "aiworker" / "cli.py"),
           "--input", str(input_path), "--job-dir", str(job_dir),
           "--preset", args.preset, "--seed", str(extra["seed"])]
    if args.n_cond:
        cmd += ["--n-cond", str(args.n_cond)]
    if args.slat_steps:
        cmd += ["--slat-steps", str(args.slat_steps)]
    if args.slat_mode:
        cmd += ["--slat-mode", args.slat_mode]
    if args.pipeline_type:
        cmd += ["--pipeline-type", args.pipeline_type]
    log = job_dir / "eval_run.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "w") as lf:
        return subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT).returncode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--preset", default="default")
    ap.add_argument("--n-cond", type=int, default=None)
    ap.add_argument("--slat-steps", type=int, default=None)
    ap.add_argument("--slat-mode", default=None)
    ap.add_argument("--pipeline-type", default=None)
    ap.add_argument("-n", "--runs", type=int, default=3)
    ap.add_argument("--seeds", default="42,43,44",
                    help="one per run; variance discipline pins 42/43/44")
    ap.add_argument("--jobs-root", default=str(REPO / "jobs-ai" / "eval"))
    a = ap.parse_args()

    src = Path(a.input) if Path(a.input).is_absolute() else REPO / a.input
    if not src.exists():
        raise SystemExit(f"input not found: {src}")
    seeds = [int(s) for s in a.seeds.split(",")][:a.runs]
    if len(seeds) < a.runs:
        seeds += [seeds[-1] + i + 1 for i in range(a.runs - len(seeds))]

    job_dirs = []
    for i, seed in enumerate(seeds):
        jd = Path(a.jobs_root) / f"{a.name}-r{i}"
        t0 = time.time()
        print(f"== run {i + 1}/{a.runs} (seed {seed}) -> {jd}")
        rc = run_worker(src, jd, a, {"seed": seed})
        print(f"   rc={rc} in {time.time() - t0:.0f}s")
        if rc != 0:
            raise SystemExit(f"run {i} failed — see {jd / 'eval_run.log'}")
        job_dirs.append(jd)

    per_run = [load_metrics(jd) for jd in job_dirs]
    keys = sorted(set.intersection(*(set(m) for m in per_run)))
    spread = {}
    for k in keys:
        vals = [m[k] for m in per_run]
        if isinstance(vals[0], bool):
            spread[k] = {"values": vals, "stable": len(set(vals)) == 1}
        else:
            spread[k] = {"mean": float(np.mean(vals)), "min": min(vals), "max": max(vals),
                         "spread": float(max(vals) - min(vals)),
                         "spread_rel": float((max(vals) - min(vals)) / abs(np.mean(vals)))
                         if np.mean(vals) else 0.0}

    import trimesh
    chamfers = []
    for ia, ib in itertools.combinations(range(len(job_dirs)), 2):
        ma = trimesh.load(job_dirs[ia] / "exports" / "model.stl", process=False)
        mb = trimesh.load(job_dirs[ib] / "exports" / "model.stl", process=False)
        mean, p95 = chamfer_permille(ma, mb)
        chamfers.append({"pair": [ia, ib], "mean_permille": round(mean, 4),
                         "p95_permille": round(p95, 4)})
        print(f"   chamfer r{ia}<->r{ib}: mean {mean:.3f}, p95 {p95:.3f}")

    out = {"name": a.name, "input": str(a.input), "preset": a.preset,
           "overrides": {"n_cond": a.n_cond, "slat_steps": a.slat_steps,
                         "slat_mode": a.slat_mode, "pipeline_type": a.pipeline_type},
           "seeds": seeds, "job_dirs": [str(j) for j in job_dirs],
           "metric_spread": spread, "inter_run_chamfer": chamfers,
           "generated": time.strftime("%Y-%m-%d %H:%M:%S")}
    dest = AIW_EVAL / f"variance-{a.name}.json"
    dest.write_text(json.dumps(out, indent=2))
    print(f"== envelope written: {dest}")


if __name__ == "__main__":
    main()
