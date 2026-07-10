"""ReconViaGen backend — Phase D stub (ICLR 2026, VGGT+TRELLIS.2 fusion, MIT).

Planned A/B candidate behind the same Backend interface. VRAM caveat from the
SOTA review: ~18GB for 16 views exceeds the 16GB card — the Phase D spike must
test reduced views / CPU offload first, or rent a cloud GPU-day for the A/B.

TODO(Phase D): implement generate() — VGGT reconstruction prior (real poses
from the capture) + TRELLIS.2 generation prior, official multi-view fusion
in ReconViaGen v0.5.
"""
from .base import Backend, BackendParams, BackendResult


class ReconViaGenBackend(Backend):
    name = "reconviagen"

    def generate(self, views: list, params: BackendParams) -> BackendResult:
        raise NotImplementedError(
            "reconviagen is a Phase D spike — use --backend trellis2_mv")
