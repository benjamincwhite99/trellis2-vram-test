"""Backend interface: N clean RGBA object views in, raw geometry out.

Backends never touch the job dir — stages/generate.py owns files and
manifests; backends own models and sampling.
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


class BackendOOM(Exception):
    """GPU out-of-memory during generation — the stage retries on a smaller
    pipeline_type (A401 ladder) instead of failing the job outright."""


@dataclass
class BackendParams:
    pipeline_type: str = "1024_cascade"
    ss_steps: int = 12
    slat_steps: int = 25
    ss_mode: str = "stochastic"      # locked upstream by JobParams.validate()
    slat_mode: str = "stochastic"
    seed: int = 42
    decimation_target: int = 200_000
    low_vram: bool = True


@dataclass
class BackendResult:
    vertices: np.ndarray             # (V, 3) float
    faces: np.ndarray                # (F, 3) int
    raw_vertex_count: int            # pre-decimation count (A402 tripwire input)
    timings: dict = field(default_factory=dict)   # phase -> seconds
    info: dict = field(default_factory=dict)      # gpu, backend versions, flags


class Backend(ABC):
    name: str = "abstract"

    @abstractmethod
    def generate(self, views: list, params: BackendParams) -> BackendResult:
        """views: list of Paths to full-res RGBA PNGs (alpha = object mask).
        Raises BackendOOM on GPU memory exhaustion."""
        raise NotImplementedError
