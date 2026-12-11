"""Public data contracts for double-double pairwise binary-tree bushing aggregation."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True, slots=True)
class DDPair:
    """Error-free compensated double-double scalar (hi + lo) with ~106-bit precision."""

    hi: float
    lo: float = 0.0

    def to_float(self) -> float:
        """Collapse compensated pair to standard IEEE-754 float64."""
        return self.hi + self.lo


@dataclass(frozen=True, slots=True)
class ZoneFoldState:
    """Fixed-size O(1) per-zone sufficient statistics supporting merge and retraction."""

    bushing_zone: str
    calibration_version: int
    count: int
    temp_mean: DDPair
    temp_m2: DDPair
    tension_mean: DDPair
    tension_m2: DDPair
    speed_sum: DDPair
    min_temp_c: float
    max_temp_c: float

    @property
    def mean_temp_c(self) -> float:
        """Collapsed zone mean melt temperature."""
        return 0.0 if self.count == 0 else self.temp_mean.to_float()

    @property
    def var_temp_c2(self) -> float:
        """Population variance of zone melt temperature guarded against negative dust."""
        if self.count <= 1:
            return 0.0
        val = self.temp_m2.to_float() / self.count
        return 0.0 if val <= 1e-18 else val

    @property
    def std_temp_c(self) -> float:
        """Population standard deviation of zone melt temperature."""
        return math.sqrt(self.var_temp_c2)

    @property
    def mean_tension_n(self) -> float:
        """Collapsed zone mean filament draw tension."""
        return 0.0 if self.count == 0 else self.tension_mean.to_float()

    @property
    def var_tension_n2(self) -> float:
        """Population variance of zone draw tension."""
        if self.count <= 1:
            return 0.0
        val = self.tension_m2.to_float() / self.count
        return 0.0 if val <= 1e-18 else val

    @property
    def mean_speed_mps(self) -> float:
        """Collapsed zone mean draw speed."""
        return 0.0 if self.count == 0 else self.speed_sum.to_float() / self.count

    def to_dict(self) -> dict[str, Any]:
        """Serialize collapsed float64 statistics for API responses and snapshots."""
        return {
            "bushing_zone": self.bushing_zone,
            "calibration_version": self.calibration_version,
            "count": self.count,
            "mean_temp_c": self.mean_temp_c,
            "var_temp_c2": self.var_temp_c2,
            "std_temp_c": self.std_temp_c,
            "mean_tension_n": self.mean_tension_n,
            "var_tension_n2": self.var_tension_n2,
            "mean_speed_mps": self.mean_speed_mps,
            "min_temp_c": self.min_temp_c if self.count > 0 else 0.0,
            "max_temp_c": self.max_temp_c if self.count > 0 else 0.0,
        }


@dataclass(frozen=True, slots=True)
class FoldSnapshot:
    """Immutable O(Z) snapshot of all folded bushing zones for a calibration epoch."""

    calibration_version: int
    total_active_count: int
    zones: dict[str, ZoneFoldState] = field(default_factory=dict)
    fold_digest: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialize all zone fold summaries deterministically ordered by zone name."""
        return {
            "calibration_version": self.calibration_version,
            "total_active_count": self.total_active_count,
            "fold_digest": self.fold_digest,
            "zones": {
                zone: state.to_dict()
                for zone, state in sorted(self.zones.items())
            },
        }
