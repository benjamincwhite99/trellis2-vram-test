"""Stage 11 — QualityReport: record-only metrics tree, no user score in v1.

Layout is flatten-compatible with the repo eval harness (numeric/bool leaves
under "metrics", dot-keyed by stage).
"""
import time

from ..shared.io_utils import jwrite


def build_quality_report(ctx, status: str, error) -> dict:
    report = {
        "status": status,
        "error": error,
        "params": ctx.params.as_dict(),
        "input_type": ctx.input_type,
        "metrics": ctx.metrics,
        "timings_s": ctx.timings,
        "stage_status": ctx.stage_status,
        "warnings": ctx.warnings,
        "errors": ctx.errors,
        "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    jwrite(ctx.job_dir / "reports" / "quality.json", report)
    return report


def quality_report(ctx):
    # The runner writes the authoritative report after the loop (so a failed
    # stage still gets one); this stage records completion of the metrics tree.
    return {"outputs": [], "stages_recorded": len(ctx.metrics)}
