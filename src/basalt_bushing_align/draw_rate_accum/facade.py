"""Batch-invariant draw-rate accumulation with per-round once-per-zone targets.

Design notes
------------
* Gradients are accumulated per ``(round_key, bushing_zone)`` sampling round and kept
  until the round is closed. A zone's actuator value for a round is an *absolute* target
  ``base + round_gain * clip(round_mean_gradient)``. Because both the base and the gain are
  fixed when the round is first claimed, delivering one round's readings whole, split,
  mixed, or out of order converges to the same per-zone speed.
* ``round_gain`` is derived from a persisted round sequence number, not from how many
  submissions the round happened to arrive in, so split delivery cannot change the gain.
* The set of ``(round, zone)`` pairs already delivered is persisted by the store. Replaying
  the same samples (concurrent retry, restart continuation) therefore changes nothing; a
  genuinely new sample of the same round only *refines* the zone toward its batch-equivalent
  absolute target.
"""

from __future__ import annotations

import math
from typing import Any, Iterable, Mapping, Set

from basalt_bushing_align.bushing_tree_fold.facade import (
    dd_add,
    dd_div,
    dd_from_float,
    dd_mul,
    dd_sub,
)
from basalt_bushing_align.bushing_tree_fold.schemas import DDPair, ZoneFoldState
from basalt_bushing_align.furnace_snap_store.schemas import CalibrationProfile

from .schemas import (
    DrawAccumConfig,
    DrawAccumSnapshot,
    DrawDecision,
    DrawStepResult,
    DrawWindowPolicy,
)

DEFAULT_ROUND_KEY = "default-round"


class DrawRateAccumulator:
    """Accumulates per-zone draw-speed targets round by round with epoch isolation."""

    def __init__(
        self,
        calibration: CalibrationProfile,
        config: DrawAccumConfig | None = None,
        window_policy: DrawWindowPolicy | None = None,
    ) -> None:
        self._config = config or DrawAccumConfig()
        self._window_policy = window_policy or DrawWindowPolicy()
        self._calibration = calibration
        self._step_index = 0
        self._micro_batches_since_step = 0
        self._round_grad_sums: dict[tuple[str, str], DDPair] = {}
        self._round_counts: dict[tuple[str, str], int] = {}
        self._round_bases: dict[tuple[str, str], float] = {}
        self._zone_speeds: dict[str, float] = {}
        self._isolated_stale_updates = 0
        self._round_seqs: dict[str, int] = {}

    # ------------------------------------------------------------------ properties
    @property
    def calibration_version(self) -> int:
        """Currently bound calibration version."""
        return self._calibration.version

    @property
    def config(self) -> DrawAccumConfig:
        """Return active draw accumulator configuration."""
        return self._config

    @property
    def window_policy(self) -> DrawWindowPolicy:
        """Return the active draw-window scheduling policy."""
        return self._window_policy

    @property
    def isolated_stale_updates(self) -> int:
        """Count of stale pending micro-batch updates discarded during version transitions."""
        return self._isolated_stale_updates

    # ------------------------------------------------------------------ lifecycle
    def switch_calibration(self, calibration: CalibrationProfile) -> int:
        """Bind accumulator to a new or rolled-back calibration and isolate stale buffers."""
        if calibration.version == self._calibration.version:
            self._calibration = calibration
            return 0
        discarded = self._micro_batches_since_step
        self._isolated_stale_updates += discarded
        self._clear_all()
        self._calibration = calibration
        return discarded

    def _clear_all(self) -> None:
        self._round_grad_sums.clear()
        self._round_counts.clear()
        self._round_bases.clear()
        self._micro_batches_since_step = 0

    def restore_state(self, step_index: int, zone_speeds: Mapping[str, float]) -> None:
        """Rehydrate persisted step index and zone speeds after a restart."""
        self._step_index = max(self._step_index, int(step_index))
        for zone, speed in sorted(zone_speeds.items()):
            self._zone_speeds[str(zone)] = float(speed)

    def restore_round_bases(self, bases: Mapping[tuple[str, str], float]) -> None:
        """Rehydrate pre-round base speeds persisted before a restart."""
        for key, speed in sorted(bases.items()):
            self._round_bases[(str(key[0]), str(key[1]))] = float(speed)

    def restore_round_states(
        self,
        states: Iterable[Mapping[str, Any]],
    ) -> None:
        """Rehydrate retained per-round gradient state persisted before a restart."""
        for row in states:
            key = (str(row["round_key"]), str(row["bushing_zone"]))
            self._round_grad_sums[key] = DDPair(
                float(row["grad_sum_hi"]), float(row["grad_sum_lo"])
            )
            self._round_counts[key] = int(row["sample_count"])
            self._round_bases[key] = float(row["base_speed_mps"])

    def round_state(
        self,
        round_key: str,
    ) -> dict[str, tuple[float, float, int, float]]:
        """Per-zone ``(hi, lo, count, base)`` for one round, for persistence."""
        result: dict[str, tuple[float, float, int, float]] = {}
        for (rkey, zone), grad_sum in sorted(self._round_grad_sums.items()):
            if rkey != round_key:
                continue
            count = self._round_counts.get((rkey, zone), 0)
            if count <= 0:
                continue
            base = self._round_bases.get((rkey, zone), self._config.base_draw_speed_mps)
            result[zone] = (grad_sum.hi, grad_sum.lo, count, base)
        return result

    def round_base(self, round_key: str, zone: str) -> float | None:
        """Return the remembered pre-round base speed for a zone, if any."""
        return self._round_bases.get((round_key, zone))

    def remember_round_base(self, round_key: str, zone: str, base_speed: float) -> None:
        """Record the pre-round base speed the first time a round touches a zone."""
        self._round_bases.setdefault((round_key, zone), float(base_speed))

    def close_round(self, round_key: str) -> None:
        """Drop retained gradients and bases for a finished sampling round."""
        for key in [k for k in self._round_grad_sums if k[0] == round_key]:
            self._round_grad_sums.pop(key, None)
            self._round_counts.pop(key, None)
        for key in [k for k in self._round_bases if k[0] == round_key]:
            self._round_bases.pop(key, None)
        if not self._round_counts:
            self._micro_batches_since_step = 0

    # ------------------------------------------------------------------ accumulation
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
        round_key: str = DEFAULT_ROUND_KEY,
    ) -> None:
        """Accumulate a folded micro-batch into that round's per-zone gradient buffers."""
        if calibration.version != self._calibration.version:
            self.switch_calibration(calibration)

        blocked = quarantined_zones or set()
        contributed = False
        for zone, state in sorted(zone_states.items()):
            if state.count == 0 or zone in blocked:
                continue
            key = (round_key, zone)
            grad_sum = self._compute_zone_grad_sum(state, calibration)
            self._round_grad_sums[key] = dd_add(
                self._round_grad_sums.get(key, DDPair(0.0, 0.0)), grad_sum
            )
            self._round_counts[key] = self._round_counts.get(key, 0) + state.count
            contributed = True
        if contributed:
            self._micro_batches_since_step += 1

    # ------------------------------------------------------------------ queries
    def pending_rounds(self) -> set[str]:
        """Return sampling rounds that still hold retained gradients."""
        return {rkey for (rkey, _zone) in self._round_counts}

    def pending_zones(
        self,
        round_key: str | None = None,
        gain: float | None = None,
    ) -> set[str]:
        """Return zones whose round-derived target still differs from the live setpoint.

        Previously applied zones reappear here only when a later shard of the same round
        changes the target, which is the intended (non-compounding) refinement path.
        """
        result: set[str] = set()
        rounds = [round_key] if round_key is not None else sorted(self.pending_rounds())
        for rkey in rounds:
            if rkey is None:
                continue
            for (count_round, zone), count in self._round_counts.items():
                if count_round != rkey or count <= 0:
                    continue
                zone_gain = self.gain_for_round_seq(self._round_seq(rkey)) if gain is None else gain
                target, _, _ = self.target_speed(zone, rkey, zone_gain)
                current = self._zone_speeds.get(zone)
                if current is None or abs(current - target) > 1e-15:
                    result.add(zone)
        return result

    def _round_seq(self, round_key: str) -> int:
        seq = self._round_seqs.get(round_key)
        return 1 if seq is None else seq

    def note_round_seq(self, round_key: str, round_seq: int) -> None:
        """Record the persisted sequence number governing this round's gain."""
        self._round_seqs[round_key] = int(round_seq)

    def pending_sample_counts(self, round_key: str | None = None) -> dict[str, int]:
        """Per-zone retained sample counts, aggregated across rounds when unspecified."""
        result: dict[str, int] = {}
        for (rkey, zone), count in self._round_counts.items():
            if round_key is not None and rkey != round_key:
                continue
            result[zone] = result.get(zone, 0) + count
        return dict(sorted(result.items()))

    def zone_gradient(self, zone: str, round_key: str | None = None) -> float | None:
        """Return the exact mean gradient for a zone (optionally scoped to one round)."""
        total = DDPair(0.0, 0.0)
        count = 0
        for (rkey, z), grad_sum in self._round_grad_sums.items():
            if z != zone:
                continue
            if round_key is not None and rkey != round_key:
                continue
            total = dd_add(total, grad_sum)
            count += self._round_counts.get((rkey, z), 0)
        if count <= 0:
            return None
        return dd_div(total, dd_from_float(count)).to_float()

    def preview_mean_gradients(self, round_key: str | None = None) -> dict[str, float]:
        """Compute canonical mean gradient per zone without mutating state."""
        result: dict[str, float] = {}
        for (rkey, zone) in sorted(self._round_counts):
            if round_key is not None and rkey != round_key:
                continue
            grad = self.zone_gradient(zone, round_key)
            if grad is not None:
                result[zone] = grad
        return result

    def effective_gain(self, step_index: int | None = None) -> float:
        """Compute deterministic decay-scheduled step gain indexed by committed step count."""
        idx = self._step_index if step_index is None else step_index
        decay = max(self._config.min_decay_factor, self._config.decay_rate ** idx)
        return self._calibration.step_gain * decay

    def gain_for_round_seq(self, round_seq: int) -> float:
        """Gain for the ``round_seq``-th sampling round of an epoch (1-based)."""
        return self.effective_gain(max(0, int(round_seq) - 1))

    def clip_gradient(self, gradient: float, max_norm: float | None = None) -> tuple[float, bool]:
        """Clip a single zone gradient to the configured norm bound (partition-invariant)."""
        bound = self._config.max_grad_norm if max_norm is None else max_norm
        if bound > 0.0 and abs(gradient) > bound:
            return (math.copysign(bound, gradient), True)
        return (gradient, False)

    # ------------------------------------------------------------------ targets
    def target_speed(
        self,
        zone: str,
        round_key: str,
        gain: float,
        base_speed: float | None = None,
    ) -> tuple[float, float, bool]:
        """Compute the absolute actuator target for a zone in a round.

        Returns ``(target_speed, clipped_gradient, was_clipped)``. The base is the zone's
        speed *before* this round first touched it, so recomputing with more samples of the
        same round yields a stable absolute target instead of compounding increments.
        """
        base = self._round_bases.get((round_key, zone))
        if base is None:
            base = (
                self._zone_speeds.get(zone, self._config.base_draw_speed_mps)
                if base_speed is None
                else base_speed
            )
            if self.zone_gradient(zone, round_key) is not None:
                self.remember_round_base(round_key, zone, base)
        elif base_speed is not None and (round_key, zone) in self._round_counts:
            # A genuinely new shard of the same round: keep the persisted pre-round base.
            base = self._round_bases[(round_key, zone)]
        grad = self.zone_gradient(zone, round_key)
        if grad is None:
            return (base, 0.0, False)
        clipped_grad, was_clipped = self.clip_gradient(grad)
        updated = base + gain * clipped_grad
        target = max(
            self._config.min_draw_speed_mps,
            min(self._config.max_draw_speed_mps, updated),
        )
        return (target, clipped_grad, was_clipped)

    def projected_zone_speed(self, zone: str, round_key: str, gain: float) -> float:
        """Speed a zone would hold once its current round target is delivered."""
        if (round_key, zone) in self._round_counts:
            target, _, _ = self.target_speed(zone, round_key, gain)
            return target
        return self._zone_speeds.get(zone, self._config.base_draw_speed_mps)

    # ------------------------------------------------------------------ decisions
    def decide_zone(
        self,
        zone: str,
        round_key: str,
        *,
        gain: float,
        base_speed: float | None = None,
        expected_zones: Iterable[str] | None = None,
        present_zones: Iterable[str] | None = None,
        round_started_ts_ms: int | None = None,
        now_ts_ms: int | None = None,
        extra_speeds: Mapping[str, float] | None = None,
    ) -> DrawDecision:
        """Decide whether ``zone`` may adjust now or should wait for neighbouring zones.

        A human-readable ``reason`` and a stable ``reason_code`` are always returned. The
        decision asks to wait only while a useful actuator window remains *and* firing with
        missing neighbours would push the projected inter-zone spread past the policy cap;
        otherwise it applies now so the window is not missed.
        """
        policy = self._window_policy
        present = set(present_zones or ())
        present.add(zone)
        expected = set(expected_zones or ())
        expected |= set(present)
        expected |= set(self._zone_speeds)
        missing = tuple(sorted(z for z in expected if z != zone and z not in present))

        target, _grad, _clipped = self.target_speed(
            zone, round_key, gain, base_speed=base_speed
        )
        peer_speeds: list[float] = []
        for (rkey, other) in sorted(self._round_counts):
            if rkey != round_key or other == zone:
                continue
            peer_speeds.append(self.projected_zone_speed(other, round_key, gain))
        for other, speed in (extra_speeds or {}).items():
            if other != zone:
                peer_speeds.append(float(speed))
        for other, speed in self._zone_speeds.items():
            if other != zone:
                peer_speeds.append(speed)
        # Missing neighbours have not reported this round yet; assume they still hold their
        # last setpoint (or the base speed) so the projected spread is not understated.
        for other in missing:
            peer_speeds.append(
                self._zone_speeds.get(other, self._config.base_draw_speed_mps)
            )
        spread = max([target] + peer_speeds) - min([target] + peer_speeds)

        if not policy.enabled:
            return DrawDecision(
                action="apply",
                reason_code="window_policy_disabled",
                reason="窗口调度未启用，按当前整批累积结果立即调速。",
                zone=zone,
                round_key=round_key,
                window_remaining_ms=0,
                pending_neighbor_zones=missing,
                projected_spread_mps=spread,
                projected_zone_speed_mps=target,
            )

        if round_started_ts_ms is None or now_ts_ms is None:
            remaining = policy.window_budget_ms
        else:
            elapsed = max(0, int(now_ts_ms) - int(round_started_ts_ms))
            remaining = max(0, policy.window_budget_ms - elapsed)

        if missing:
            if remaining < policy.min_useful_wait_ms:
                return DrawDecision(
                    action="apply",
                    reason_code="window_expiring_apply_now",
                    reason=(
                        f"调速窗口仅余 {remaining} ms，低于最小有效等待 "
                        f"{policy.min_useful_wait_ms} ms，先调以免错过窗口；邻区 "
                        f"{','.join(missing)} 未齐，区际速差可能达 {spread:.3f} m/s。"
                    ),
                    zone=zone,
                    round_key=round_key,
                    window_remaining_ms=remaining,
                    pending_neighbor_zones=missing,
                    projected_spread_mps=spread,
                    projected_zone_speed_mps=target,
                )
            if spread > policy.max_spread_mps:
                return DrawDecision(
                    action="wait",
                    reason_code="await_neighbor_zones_exceed_spread",
                    reason=(
                        f"邻区 {','.join(missing)} 尚未到齐，若立即调速预计区际速差 "
                        f"{spread:.3f} m/s 超过阈值 {policy.max_spread_mps:.3f} m/s；"
                        f"窗口尚余 {remaining} ms，先等齐可避免拉大速差。"
                    ),
                    zone=zone,
                    round_key=round_key,
                    window_remaining_ms=remaining,
                    pending_neighbor_zones=missing,
                    projected_spread_mps=spread,
                    projected_zone_speed_mps=target,
                )
            return DrawDecision(
                action="wait",
                reason_code="await_neighbor_zones_spread_acceptable",
                reason=(
                    f"邻区 {','.join(missing)} 尚未到齐，但预计区际速差 {spread:.3f} m/s "
                    f"未超过阈值 {policy.max_spread_mps:.3f} m/s；窗口尚余 {remaining} ms，"
                    f"继续等待以对齐整批。"
                ),
                zone=zone,
                round_key=round_key,
                window_remaining_ms=remaining,
                pending_neighbor_zones=missing,
                projected_spread_mps=spread,
                projected_zone_speed_mps=target,
            )

        expiring = remaining < policy.min_useful_wait_ms
        return DrawDecision(
            action="apply",
            reason_code="window_expiring_apply_now" if expiring else "neighbors_ready_apply",
            reason=(
                f"调速窗口仅余 {remaining} ms，低于最小有效等待 "
                f"{policy.min_useful_wait_ms} ms，立即调速。"
                if expiring
                else "本区与邻区读数已齐且调速窗口充足，立即调速。"
            ),
            zone=zone,
            round_key=round_key,
            window_remaining_ms=remaining,
            pending_neighbor_zones=(),
            projected_spread_mps=spread,
            projected_zone_speed_mps=target,
        )

    # ------------------------------------------------------------------ application
    def mark_zone_applied(
        self,
        zone: str,
        round_key: str,
        speed: float,
        *,
        step_index: int | None = None,
    ) -> None:
        """Record a delivered actuator target (retaining round totals for later refinement)."""
        self._zone_speeds[zone] = float(speed)
        if step_index is not None:
            self._step_index = max(self._step_index, int(step_index))

    def apply_step(self) -> DrawStepResult:
        """Clip the accumulated L2 gradient norm, apply updates, and clear pending state.

        This is the whole-batch entry point: all retained zones are treated as one step,
        which is what the parity auditor and benchmark use.
        """
        raw_grads = self.preview_mean_gradients()
        ordered = sorted(raw_grads)
        sq_sum_dd = DDPair(0.0, 0.0)
        for zone in ordered:
            val_dd = dd_from_float(raw_grads[zone])
            sq_sum_dd = dd_add(sq_sum_dd, dd_mul(val_dd, val_dd))
        raw_norm = math.sqrt(max(0.0, sq_sum_dd.to_float()))

        max_norm = self._config.max_grad_norm
        if raw_norm > max_norm and raw_norm > 0.0:
            scale = max_norm / raw_norm
            clipped = {zone: raw_grads[zone] * scale for zone in ordered}
            clipped_norm = max_norm
            was_clipped = True
        else:
            clipped = dict(raw_grads)
            clipped_norm = raw_norm
            was_clipped = False

        gain = self.effective_gain(self._step_index)
        for zone in ordered:
            base = self._zone_speeds.get(zone, self._config.base_draw_speed_mps)
            updated = base + gain * clipped[zone]
            self._zone_speeds[zone] = max(
                self._config.min_draw_speed_mps,
                min(self._config.max_draw_speed_mps, updated),
            )

        applied_rounds = self.pending_rounds()
        self._step_index += 1
        self._clear_all()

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
            newly_applied_zones=tuple(ordered),
            skipped_applied_zones=(),
            round_keys=tuple(sorted(applied_rounds)),
        )

    def snapshot(self) -> DrawAccumSnapshot:
        """Return an immutable snapshot of current accumulator and speed setpoints."""
        return DrawAccumSnapshot(
            calibration_version=self._calibration.version,
            step_index=self._step_index,
            pending_micro_batches=self._micro_batches_since_step,
            pending_sample_counts=self.pending_sample_counts(),
            zone_draw_speeds_mps=dict(sorted(self._zone_speeds.items())),
            isolated_stale_updates=self._isolated_stale_updates,
            pending_gradient_sums=self.preview_mean_gradients(),
            pending_rounds=tuple(sorted(self.pending_rounds())),
        )
