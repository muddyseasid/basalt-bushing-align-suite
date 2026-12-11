"""Batch-invariant draw-rate gradient accumulator with clipping and version isolation."""

from __future__ import annotations

import math
from typing import Mapping, Set

from basalt_bushing_align.bushing_tree_fold.facade import (
    dd_add,
    dd_div,
    dd_from_float,
    dd_mul,
    dd_sub,
)
from basalt_bushing_align.bushing_tree_fold.schemas import DDPair, ZoneFoldState
from basalt_bushing_align.furnace_snap_store.schemas import CalibrationProfile

from .schemas import DrawAccumConfig, DrawAccumSnapshot, DrawStepResult


class DrawRateAccumulator:
    """Accumulates draw-speed gradients across micro-batches with strict epoch isolation."""

    def __init__(
        self,
        calibration: CalibrationProfile,
        config: DrawAccumConfig | None = None,
    ) -> None:
        self._config = config or DrawAccumConfig()
        self._calibration = calibration
        self._step_index = 0
        self._pending_micro_batches = 0
        self._pending_grad_sums: dict[str, DDPair] = {}
        self._pending_counts: dict[str, int] = {}
        self._zone_speeds: dict[str, float] = {}
        self._isolated_stale_updates = 0

    @property
    def calibration_version(self) -> int:
        """Currently bound calibration version."""
        return self._calibration.version

    @property
    def isolated_stale_updates(self) -> int:
        """Count of stale pending micro-batch updates discarded during version transitions."""
        return self._isolated_stale_updates

    def switch_calibration(self, calibration: CalibrationProfile) -> int:
        """Bind accumulator to a new or rolled-back calibration and isolate stale buffers.

        Returns the number of pending micro-batches discarded from the old epoch.
        """
        if calibration.version == self._calibration.version:
            self._calibration = calibration
            return 0
        discarded = self._pending_micro_batches
        self._isolated_stale_updates += discarded
        self._pending_grad_sums.clear()
        self._pending_counts.clear()
        self._pending_micro_batches = 0
        self._calibration = calibration
        return discarded

    def _compute_zone_grad_sum(
        self,
        state: ZoneFoldState,
        calibration: CalibrationProfile,
    ) -> DDPair:
        """Compute linear per-zone gradient sum exact under arbitrary micro-batch splits."""
        if state.count == 0:
            return DDPair(0.0, 0.0)
        temp_err = dd_sub(state.temp_mean, dd_from_float(calibration.target_temp_c))
        tension_err = dd_sub(dd_from_float(calibration.target_tension_n), state.tension_mean)
        per_sample = dd_add(
            dd_mul(temp_err, dd_from_float(self._config.temp_coeff)),
            dd_mul(tension_err, dd_from_float(self._config.tension_coeff)),
        )
        return dd_mul(per_sample, dd_from_float(state.count))

    def accumulate_zones(
        self,
        zone_states: Mapping[str, ZoneFoldState],
        calibration: CalibrationProfile,
        quarantined_zones: Set[str] | None = None,
    ) -> None:
        """Accumulate a folded micro-batch into pending double-double gradient buffers."""
        if calibration.version != self._calibration.version:
            self.switch_calibration(calibration)

        blocked = quarantined_zones or set()
        contributed = False
        for zone, state in sorted(zone_states.items()):
            if state.count == 0 or zone in blocked:
                continue
            grad_sum = self._compute_zone_grad_sum(state, calibration)
            prev = self._pending_grad_sums.get(zone, DDPair(0.0, 0.0))
            self._pending_grad_sums[zone] = dd_add(prev, grad_sum)
            self._pending_counts[zone] = self._pending_counts.get(zone, 0) + state.count
            contributed = True
        if contributed:
            self._pending_micro_batches += 1

    def preview_mean_gradients(self) -> dict[str, float]:
        """Compute current canonical mean gradient per zone without mutating step state."""
        result: dict[str, float] = {}
        for zone in sorted(self._pending_counts):
            cnt = self._pending_counts[zone]
            if cnt <= 0:
                continue
            mean_dd = dd_div(self._pending_grad_sums[zone], dd_from_float(cnt))
            result[zone] = mean_dd.to_float()
        return result

    def effective_gain(self, step_index: int | None = None) -> float:
        """Compute deterministic decay-scheduled step gain indexed by committed step count."""
        idx = self._step_index if step_index is None else step_index
        decay = max(self._config.min_decay_factor, self._config.decay_rate ** idx)
        return self._calibration.step_gain * decay

    def apply_step(self) -> DrawStepResult:
        """Clip accumulated L2 gradient norm, apply draw-speed update, and clear pending state."""
        raw_grads = self.preview_mean_gradients()
        ordered_zones = sorted(raw_grads)

        sq_sum_dd = DDPair(0.0, 0.0)
        for zone in ordered_zones:
            val_dd = dd_from_float(raw_grads[zone])
            sq_sum_dd = dd_add(sq_sum_dd, dd_mul(val_dd, val_dd))
        raw_norm = math.sqrt(max(0.0, sq_sum_dd.to_float()))

        max_norm = self._config.max_grad_norm
        if raw_norm > max_norm and raw_norm > 0.0:
            scale = max_norm / raw_norm
            clipped = {zone: raw_grads[zone] * scale for zone in ordered_zones}
            clipped_norm = max_norm
            was_clipped = True
        else:
            clipped = dict(raw_grads)
            clipped_norm = raw_norm
            was_clipped = False

        gain = self.effective_gain(self._step_index)
        for zone in ordered_zones:
            base = self._zone_speeds.get(zone, self._config.base_draw_speed_mps)
            updated = base + gain * clipped[zone]
            bounded = max(
                self._config.min_draw_speed_mps,
                min(self._config.max_draw_speed_mps, updated),
            )
            self._zone_speeds[zone] = bounded

        self._step_index += 1
        self._pending_grad_sums.clear()
        self._pending_counts.clear()
        self._pending_micro_batches = 0

        return DrawStepResult(
            calibration_version=self._calibration.version,
            step_index=self._step_index,
            effective_gain=gain,
            raw_l2_norm=raw_norm,
            clipped_l2_norm=clipped_norm,
            was_clipped=was_clipped,
            zone_gradients=clipped,
            zone_draw_speeds_mps=dict(sorted(self._zone_speeds.items())),
            isolated_stale_updates=self._isolated_stale_updates,
        )

    def snapshot(self) -> DrawAccumSnapshot:
        """Return an immutable snapshot of current accumulator and speed setpoints."""
        return DrawAccumSnapshot(
            calibration_version=self._calibration.version,
            step_index=self._step_index,
            pending_micro_batches=self._pending_micro_batches,
            pending_sample_counts=dict(sorted(self._pending_counts.items())),
            zone_draw_speeds_mps=dict(sorted(self._zone_speeds.items())),
            isolated_stale_updates=self._isolated_stale_updates,
        )
