"""Public data contracts for filament breakage pulse detection and zone drift fencing."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True, slots=True)
class DriftPolicy:
    """Parameters for overflow-safe severity weighting and outlier zone quarantine."""

    severity_temp_scale: float = 1.0
    severity_tension_scale: float = 3.0
    spread_alarm_std_c: float = 4.5
    temperature_softmax_tau: float = 1.0
    min_exp_arg: float = -700.0
    # Phase-2 hook: reserved soft downweighting decay factor for gradual outlier attenuation.
    soft_downweight_alpha: float = 0.0


@dataclass(frozen=True, slots=True)
class DriftAlert:
    """Diagnostic alert emitted when a bushing zone exhibits thermal drift or filament break."""

    bushing_zone: str
    calibration_version: int
    reason: str
    temp_offset_c: float
    mean_tension_n: float
    temp_std_c: float
    severity_score: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize alert payload to JSON-compatible dictionary."""
        return {
            "bushing_zone": self.bushing_zone,
            "calibration_version": self.calibration_version,
            "reason": self.reason,
            "temp_offset_c": self.temp_offset_c,
            "mean_tension_n": self.mean_tension_n,
            "temp_std_c": self.temp_std_c,
            "severity_score": self.severity_score,
        }


@dataclass(frozen=True, slots=True)
class DriftFenceReport:
    """Evaluation summary of severity weights, healthy zones, and quarantined zones."""

    calibration_version: int
    zone_severity_scores: dict[str, float] = field(default_factory=dict)
    zone_weights: dict[str, float] = field(default_factory=dict)
    healthy_zones: tuple[str, ...] = field(default_factory=tuple)
    quarantined_zones: tuple[str, ...] = field(default_factory=tuple)
    alerts: tuple[DriftAlert, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        """Serialize drift fence report deterministically for APIs and logs."""
        return {
            "calibration_version": self.calibration_version,
            "zone_severity_scores": dict(sorted(self.zone_severity_scores.items())),
            "zone_weights": dict(sorted(self.zone_weights.items())),
            "healthy_zones": list(self.healthy_zones),
            "quarantined_zones": list(self.quarantined_zones),
            "alerts": [alert.to_dict() for alert in self.alerts],
        }
