"""Public data contracts for high-baseline melt temperature moment normalization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class NormConfig:
    """Configuration governing baseline offset normalization and degeneracy guards."""

    calibration_version: int = 1
    reference_temp_c: float = 1380.0
    min_variance_eps: float = 1e-18
    zscore_clip: float = 12.0
    use_sample_variance: bool = False


@dataclass(frozen=True, slots=True)
class NormalizedReading:
    """Single reading annotated with stable offset delta and standardized z-score."""

    frame_id: str
    bushing_zone: str
    tip_index: int
    raw_temp_c: float
    centered_temp_c: float
    zscore: float
    offset_from_target_c: float


@dataclass(frozen=True, slots=True)
class ZoneMomentProfile:
    """Offset-safe central moment statistics and standardized values for a bushing zone."""

    bushing_zone: str
    calibration_version: int
    count: int
    anchor_c: float
    mean_c: float
    variance_c2: float
    std_c: float
    offset_from_target_c: float
    is_empty: bool
    is_degenerate: bool
    normalized: tuple[NormalizedReading, ...]

    def to_summary_dict(self) -> dict[str, Any]:
        """Serialize compact zone moment statistics for diagnostics and APIs."""
        return {
            "bushing_zone": self.bushing_zone,
            "calibration_version": self.calibration_version,
            "count": self.count,
            "anchor_c": self.anchor_c,
            "mean_c": self.mean_c,
            "variance_c2": self.variance_c2,
            "std_c": self.std_c,
            "offset_from_target_c": self.offset_from_target_c,
            "is_empty": self.is_empty,
            "is_degenerate": self.is_degenerate,
        }
