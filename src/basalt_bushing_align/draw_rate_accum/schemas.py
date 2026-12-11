"""Public data contracts for basalt filament draw-rate gradient accumulation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True, slots=True)
class DrawAccumConfig:
    """Hyperparameters for batch-invariant draw-rate gradient accumulation and clipping."""

    base_draw_speed_mps: float = 18.0
    min_draw_speed_mps: float = 8.0
    max_draw_speed_mps: float = 42.0
    temp_coeff: float = 0.015
    tension_coeff: float = 0.12
    max_grad_norm: float = 1.5
    decay_rate: float = 0.96
    min_decay_factor: float = 0.10


@dataclass(frozen=True, slots=True)
class DrawStepResult:
    """Result emitted when accumulated micro-batch gradients are applied as one step."""

    calibration_version: int
    step_index: int
    effective_gain: float
    raw_l2_norm: float
    clipped_l2_norm: float
    was_clipped: bool
    zone_gradients: dict[str, float]
    zone_draw_speeds_mps: dict[str, float]
    isolated_stale_updates: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize draw step outcome to a JSON-compatible mapping."""
        return {
            "calibration_version": self.calibration_version,
            "step_index": self.step_index,
            "effective_gain": self.effective_gain,
            "raw_l2_norm": self.raw_l2_norm,
            "clipped_l2_norm": self.clipped_l2_norm,
            "was_clipped": self.was_clipped,
            "zone_gradients": dict(sorted(self.zone_gradients.items())),
            "zone_draw_speeds_mps": dict(sorted(self.zone_draw_speeds_mps.items())),
            "isolated_stale_updates": self.isolated_stale_updates,
        }


@dataclass(frozen=True, slots=True)
class DrawAccumSnapshot:
    """Observable snapshot of the accumulator state across bushing zones."""

    calibration_version: int
    step_index: int
    pending_micro_batches: int
    pending_sample_counts: dict[str, int] = field(default_factory=dict)
    zone_draw_speeds_mps: dict[str, float] = field(default_factory=dict)
    isolated_stale_updates: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Serialize accumulator snapshot for inspection APIs."""
        return {
            "calibration_version": self.calibration_version,
            "step_index": self.step_index,
            "pending_micro_batches": self.pending_micro_batches,
            "pending_sample_counts": dict(sorted(self.pending_sample_counts.items())),
            "zone_draw_speeds_mps": dict(sorted(self.zone_draw_speeds_mps.items())),
            "isolated_stale_updates": self.isolated_stale_updates,
        }
