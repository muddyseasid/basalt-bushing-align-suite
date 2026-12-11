"""Filament drift monitoring with shifted-max overflow/underflow-safe weighting."""

from __future__ import annotations

import math
from typing import Mapping

from basalt_bushing_align.bushing_tree_fold.schemas import ZoneFoldState
from basalt_bushing_align.furnace_snap_store.schemas import CalibrationProfile
from basalt_bushing_align.melt_offset_norm.schemas import ZoneMomentProfile
from basalt_bushing_align.nozzle_frame_ingest.schemas import NozzleReading

from .schemas import DriftAlert, DriftFenceReport, DriftPolicy


def stable_softmax_weights(
    scores: Mapping[str, float],
    tau: float = 1.0,
    min_exp_arg: float = -700.0,
) -> dict[str, float]:
    """Compute overflow/underflow-safe normalized weights via max-shifted exponentials.

    Handles extreme magnitudes (e.g. -1000 or +1000) without OverflowError, inf, or NaN.
    """
    if not scores:
        return {}
    if tau <= 0.0 or not math.isfinite(tau):
        raise ValueError(f"Softmax temperature tau must be finite and positive, got {tau}")

    ordered_keys = sorted(scores)
    scaled: dict[str, float] = {}
    for key in ordered_keys:
        val = float(scores[key])
        if not math.isfinite(val):
            raise ValueError(f"Non-finite score for zone {key}: {val}")
        scaled[key] = val / tau

    max_val = max(scaled.values())
    exps: dict[str, float] = {}
    total = 0.0
    for key in ordered_keys:
        shifted = scaled[key] - max_val
        if shifted < min_exp_arg:
            w = 0.0
        else:
            w = math.exp(shifted)
        exps[key] = w
        total += w

    if total <= 0.0 or not math.isfinite(total):
        uniform = 1.0 / len(ordered_keys)
        return {key: uniform for key in ordered_keys}

    return {key: exps[key] / total for key in ordered_keys}


class FilamentDriftFence:
    """Evaluates folded bushing zones for thermal drift and broken-filament isolation."""

    def __init__(self, policy: DriftPolicy | None = None) -> None:
        self._policy = policy or DriftPolicy()

    @property
    def policy(self) -> DriftPolicy:
        """Return active drift fence policy."""
        return self._policy

    def compute_zone_severity(
        self,
        state: ZoneFoldState,
        calibration: CalibrationProfile,
    ) -> float:
        """Compute deterministic anomaly severity score from folded zone statistics."""
        temp_dev = abs(state.mean_temp_c - calibration.target_temp_c)
        tension_drop = max(0.0, calibration.target_tension_n - state.mean_tension_n)
        return (
            self._policy.severity_temp_scale * temp_dev
            + self._policy.severity_tension_scale * tension_drop
            + 0.5 * state.std_temp_c
        )

    def evaluate(
        self,
        zone_states: Mapping[str, ZoneFoldState],
        calibration: CalibrationProfile,
        norm_profiles: Mapping[str, ZoneMomentProfile] | None = None,
    ) -> DriftFenceReport:
        """Score zones, compute overflow-safe anomaly weights, and quarantine outlier zones."""
        scores: dict[str, float] = {}
        healthy: list[str] = []
        quarantined: list[str] = []
        alerts: list[DriftAlert] = []

        for zone, state in sorted(zone_states.items()):
            if state.count == 0:
                continue
            severity = self.compute_zone_severity(state, calibration)
            scores[zone] = severity

            temp_offset = state.mean_temp_c - calibration.target_temp_c
            std_c = state.std_temp_c
            if norm_profiles and zone in norm_profiles and not norm_profiles[zone].is_empty:
                std_c = norm_profiles[zone].std_c

            reasons: list[str] = []
            if abs(temp_offset) > calibration.drift_alarm_c:
                reasons.append("thermal_drift_exceeded")
            if state.mean_tension_n < calibration.min_tension_n:
                reasons.append("filament_tension_drop")
            if std_c > self._policy.spread_alarm_std_c:
                reasons.append("thermal_spread_spike")

            if reasons:
                quarantined.append(zone)
                alerts.append(
                    DriftAlert(
                        bushing_zone=zone,
                        calibration_version=calibration.version,
                        reason=",".join(reasons),
                        temp_offset_c=temp_offset,
                        mean_tension_n=state.mean_tension_n,
                        temp_std_c=std_c,
                        severity_score=severity,
                    )
                )
            else:
                healthy.append(zone)

        weights = stable_softmax_weights(
            scores,
            tau=self._policy.temperature_softmax_tau,
            min_exp_arg=self._policy.min_exp_arg,
        )
        return DriftFenceReport(
            calibration_version=calibration.version,
            zone_severity_scores=scores,
            zone_weights=weights,
            healthy_zones=tuple(healthy),
            quarantined_zones=tuple(quarantined),
            alerts=tuple(alerts),
        )

    def detect_single_frame_shocks(
        self,
        readings: list[NozzleReading] | tuple[NozzleReading, ...],
        calibration: CalibrationProfile,
    ) -> list[str]:
        """Flag individual frame IDs showing acute filament-break tension collapse."""
        shock_ids: list[str] = []
        for item in readings:
            if item.is_padding or item.is_plugged or item.retracted or item.is_timeout:
                continue
            if item.draw_tension_n < calibration.min_tension_n * 0.65:
                shock_ids.append(item.frame_id)
        return sorted(shock_ids)
