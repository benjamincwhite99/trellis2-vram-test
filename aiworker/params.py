"""Job parameters and presets.

PRESETS (locked decisions, 2026-07-07):
  fast    — 512 / ss12 / slat12 / n_cond 4        (~4-6 min, smoke tests)
  default — 1024_cascade / ss12 / slat25 / n_cond 8  (~11-16 min budget)
  quality — 1536_cascade / ss25 / slat50 / multidiffusion  (20-30 min, A/B only)

ss_mode is hard-locked to 'stochastic': multidiffusion averages the occupancy
prediction and collapses the vertex count (documented multi-view port fix).
"""
from dataclasses import asdict, dataclass, fields

PIPELINE_TYPES = ("512", "1024", "1024_cascade", "1536_cascade")
SLAT_MODES = ("stochastic", "multidiffusion")
BACKENDS = ("trellis2_mv", "reconviagen")

PRESETS = {
    "fast": dict(pipeline_type="512", ss_steps=12, slat_steps=12, n_cond=4),
    "default": dict(pipeline_type="1024_cascade", ss_steps=12, slat_steps=25, n_cond=8),
    "quality": dict(pipeline_type="1536_cascade", ss_steps=25, slat_steps=50,
                    slat_mode="multidiffusion", n_cond=8),
}


@dataclass(frozen=True)
class JobParams:
    preset: str = "default"
    backend: str = "trellis2_mv"

    # Backend generation knobs
    pipeline_type: str = "1024_cascade"
    ss_steps: int = 12
    slat_steps: int = 25
    ss_mode: str = "stochastic"          # LOCKED — see module docstring
    slat_mode: str = "stochastic"
    n_cond: int = 8                      # tier-2 conditioning views (4-16)
    seed: int = 42
    decimation_target: int = 200_000     # print-grade face budget

    # Frame selection (tier 1)
    pool_min: int = 24
    pool_max: int = 40
    flow_bins: int = 32

    # Postprocess / export
    smooth_iters: int = 0                # Taubin default 0: voxel meshes are
                                         # already smooth; smoothing eats detail
    target_size_mm: float = 100.0

    def validate(self) -> "JobParams":
        if self.preset not in PRESETS:
            raise ValueError(f"unknown preset: {self.preset}")
        if self.backend not in BACKENDS:
            raise ValueError(f"unknown backend: {self.backend}")
        if self.pipeline_type not in PIPELINE_TYPES:
            raise ValueError(f"unknown pipeline_type: {self.pipeline_type}")
        if self.ss_mode != "stochastic":
            raise ValueError("ss_mode is locked to 'stochastic' (multidiffusion "
                             "collapses vertex count on sparse structure)")
        if self.slat_mode not in SLAT_MODES:
            raise ValueError(f"unknown slat_mode: {self.slat_mode}")
        if not 4 <= self.n_cond <= 16:
            raise ValueError(f"n_cond must be 4-16, got {self.n_cond}")
        if not 4 <= self.pool_min <= self.pool_max:
            raise ValueError(f"bad pool bounds: [{self.pool_min}, {self.pool_max}]")
        if self.ss_steps < 1 or self.slat_steps < 1:
            raise ValueError("sampler steps must be >= 1")
        if self.target_size_mm <= 0:
            raise ValueError("target_size_mm must be > 0")
        if self.decimation_target < 1000:
            raise ValueError("decimation_target unreasonably low")
        if self.smooth_iters < 0:
            raise ValueError("smooth_iters must be >= 0")
        return self

    def as_dict(self) -> dict:
        return asdict(self)


def make_params(preset: str = "default", **overrides) -> JobParams:
    """Preset base + explicit overrides (None values ignored). Validates."""
    if preset not in PRESETS:
        raise ValueError(f"unknown preset: {preset} (choose from {sorted(PRESETS)})")
    known = {f.name for f in fields(JobParams)}
    unknown = set(overrides) - known
    if unknown:
        raise ValueError(f"unknown params: {sorted(unknown)}")
    merged = {"preset": preset, **PRESETS[preset],
              **{k: v for k, v in overrides.items() if v is not None}}
    return JobParams(**merged).validate()
