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
class DrawWindowPolicy:
    """Timing policy balancing the actuator window against inter-zone speed spread.

    ``window_budget_ms`` is how long after the first sample of a sampling round the
    draw-speed setpoint can still influence the winding window. When neighbouring zones
    have not reported yet, applying early risks stretching the inter-zone speed spread;
    waiting may miss the window. The accumulator decides and reports why.
    """

    window_budget_ms: int = 4_000
    max_spread_mps: float = 1.2
    # Smallest remaining window worth waiting for; below this, applying is preferred.
    min_useful_wait_ms: int = 250

    @property
    def enabled(self) -> bool:
        """Whether window-aware scheduling is active."""
        return self.window_budget_ms > 0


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
    newly_applied_zones: tuple[str, ...] = field(default_factory=tuple)
    skipped_applied_zones: tuple[str, ...] = field(default_factory=tuple)
    round_keys: tuple[str, ...] = field(default_factory=tuple)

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
            "newly_applied_zones": list(self.newly_applied_zones),
            "skipped_applied_zones": list(self.skipped_applied_zones),
            "round_keys": list(self.round_keys),
        }


@dataclass(frozen=True, slots=True)
class DrawDecision:
    """Outcome of deciding whether a zone's draw-speed step may fire inside the window.

    ``action`` is ``"apply"`` when the step fires now, or ``"wait"`` when the external
    scheduler should hold until the missing neighbouring zones report.
    """

    action: str
    reason_code: str
    reason: str
    zone: str
    window_remaining_ms: int
    pending_neighbor_zones: tuple[str, ...] = field(default_factory=tuple)
    projected_spread_mps: float = 0.0
    projected_zone_speed_mps: float = 0.0
    applied: bool = False
    round_key: str = ""

    @property
    def should_apply(self) -> bool:
        """Whether the decision authorizes mutating actuator state now."""
        return self.action == "apply"

    def to_dict(self) -> dict[str, Any]:
        """Serialize the scheduling decision and its rationale."""
        return {
            "action": self.action,
            "should_apply": self.should_apply,
            "reason_code": self.reason_code,
            "reason": self.reason,
            "zone": self.zone,
            "round_key": self.round_key,
            "window_remaining_ms": self.window_remaining_ms,
            "pending_neighbor_zones": list(self.pending_neighbor_zones),
            "projected_spread_mps": self.projected_spread_mps,
            "projected_zone_speed_mps": self.projected_zone_speed_mps,
            "applied": self.applied,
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
    pending_gradient_sums: dict[str, float] = field(default_factory=dict)
    pending_rounds: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        """Serialize accumulator snapshot for inspection APIs."""
        return {
            "calibration_version": self.calibration_version,
            "step_index": self.step_index,
            "pending_micro_batches": self.pending_micro_batches,
            "pending_sample_counts": dict(sorted(self.pending_sample_counts.items())),
            "zone_draw_speeds_mps": dict(sorted(self.zone_draw_speeds_mps.items())),
            "isolated_stale_updates": self.isolated_stale_updates,
            "pending_gradient_sums": dict(sorted(self.pending_gradient_sums.items())),
            "pending_rounds": list(self.pending_rounds),
        }
