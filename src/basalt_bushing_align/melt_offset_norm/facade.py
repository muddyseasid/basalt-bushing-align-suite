"""Offset-safe central moment estimation and standardization for high-baseline melt fields."""

from __future__ import annotations

import math
from typing import Iterable, Sequence

from basalt_bushing_align.nozzle_frame_ingest.schemas import IngestedBatch, NozzleReading

from .schemas import NormConfig, NormalizedReading, ZoneMomentProfile


def _compensated_tree_sum(values: Sequence[float]) -> tuple[float, float]:
    """Sum a sequence via pairwise binary tree with error-free split compensation."""
    if not values:
        return (0.0, 0.0)
    layer: list[tuple[float, float]] = [(float(v), 0.0) for v in values]
    while len(layer) > 1:
        nxt: list[tuple[float, float]] = []
        limit = len(layer)
        idx = 0
        while idx + 1 < limit:
            a_hi, a_lo = layer[idx]
            b_hi, b_lo = layer[idx + 1]
            s = a_hi + b_hi
            v = s - a_hi
            err = (a_hi - (s - v)) + (b_hi - v)
            lo = a_lo + b_lo + err
            hi = s + lo
            rem = lo - (hi - s)
            nxt.append((hi, rem))
            idx += 2
        if idx < limit:
            nxt.append(layer[idx])
        layer = nxt
    return layer[0]


def compute_shifted_moments(
    values: Sequence[float],
    min_variance_eps: float = 1e-18,
    use_sample_variance: bool = False,
) -> tuple[float, float, float, float, bool]:
    """Compute (anchor, mean, variance, std, is_degenerate) immune to large-offset cancellation.

    The values are sorted before anchor selection and tree reduction so the output is
    strictly invariant to arrival order even under 1e8+ baseline offsets.
    """
    n = len(values)
    if n == 0:
        return (0.0, 0.0, 0.0, 0.0, True)

    ordered = sorted(float(v) for v in values)
    anchor = ordered[n // 2]

    deltas = [v - anchor for v in ordered]
    sum_d_hi, sum_d_lo = _compensated_tree_sum(deltas)
    mean_delta = (sum_d_hi + sum_d_lo) / n
    mean_val = anchor + mean_delta

    if n == 1:
        return (anchor, mean_val, 0.0, 0.0, True)

    # Two-pass anchor-centered second central moment eliminates catastrophic cancellation.
    centered = [(d - mean_delta) for d in deltas]
    sq_terms = [c * c for c in centered]
    sum_sq_hi, sum_sq_lo = _compensated_tree_sum(sq_terms)
    m2_val = max(0.0, sum_sq_hi + sum_sq_lo)

    denom = (n - 1) if use_sample_variance else n
    variance = m2_val / denom
    if variance <= min_variance_eps:
        return (anchor, mean_val, 0.0, 0.0, True)
    return (anchor, mean_val, variance, math.sqrt(variance), False)


class MeltOffsetNormalizer:
    """Normalizes high-baseline basalt melt readings per zone with degeneracy protection."""

    def __init__(self, config: NormConfig | None = None) -> None:
        self._config = config or NormConfig()

    @property
    def config(self) -> NormConfig:
        """Return active normalization configuration."""
        return self._config

    def with_calibration(
        self,
        calibration_version: int,
        reference_temp_c: float,
    ) -> MeltOffsetNormalizer:
        """Create a normalizer bound to a specific active calibration version."""
        return MeltOffsetNormalizer(
            NormConfig(
                calibration_version=calibration_version,
                reference_temp_c=reference_temp_c,
                min_variance_eps=self._config.min_variance_eps,
                zscore_clip=self._config.zscore_clip,
                use_sample_variance=self._config.use_sample_variance,
            )
        )

    def normalize_zone(
        self,
        bushing_zone: str,
        readings: Iterable[NozzleReading],
    ) -> ZoneMomentProfile:
        """Compute offset-safe moments and z-scores for a single bushing zone."""
        active = sorted(
            (
                r
                for r in readings
                if not r.is_padding
                and not r.is_plugged
                and not r.retracted
                and not r.is_timeout
                and r.bushing_zone == bushing_zone
            ),
            key=lambda r: (r.bushing_zone, r.tip_index, r.event_ts_ms, r.frame_id),
        )
        if not active:
            return ZoneMomentProfile(
                bushing_zone=bushing_zone,
                calibration_version=self._config.calibration_version,
                count=0,
                anchor_c=self._config.reference_temp_c,
                mean_c=0.0,
                variance_c2=0.0,
                std_c=0.0,
                offset_from_target_c=0.0,
                is_empty=True,
                is_degenerate=True,
                normalized=(),
            )

        temps = [r.melt_temp_c for r in active]
        anchor, mean_c, variance_c2, std_c, is_degenerate = compute_shifted_moments(
            temps,
            min_variance_eps=self._config.min_variance_eps,
            use_sample_variance=self._config.use_sample_variance,
        )
        clip = self._config.zscore_clip
        normalized_items: list[NormalizedReading] = []
        for item in active:
            centered = (item.melt_temp_c - anchor) - (mean_c - anchor)
            if is_degenerate or std_c <= 0.0:
                zscore = 0.0
            else:
                raw_z = centered / std_c
                zscore = max(-clip, min(clip, raw_z))
            normalized_items.append(
                NormalizedReading(
                    frame_id=item.frame_id,
                    bushing_zone=bushing_zone,
                    tip_index=item.tip_index,
                    raw_temp_c=item.melt_temp_c,
                    centered_temp_c=centered,
                    zscore=zscore,
                    offset_from_target_c=item.melt_temp_c - self._config.reference_temp_c,
                )
            )

        return ZoneMomentProfile(
            bushing_zone=bushing_zone,
            calibration_version=self._config.calibration_version,
            count=len(active),
            anchor_c=anchor,
            mean_c=mean_c,
            variance_c2=variance_c2,
            std_c=std_c,
            offset_from_target_c=mean_c - self._config.reference_temp_c,
            is_empty=False,
            is_degenerate=is_degenerate,
            normalized=tuple(normalized_items),
        )

    def normalize_batch(
        self,
        batch: IngestedBatch,
    ) -> dict[str, ZoneMomentProfile]:
        """Normalize all active zones inside an ingested batch deterministically."""
        by_zone: dict[str, list[NozzleReading]] = {}
        for item in batch.active_readings:
            if item.is_padding or item.is_plugged or item.retracted or item.is_timeout:
                continue
            by_zone.setdefault(item.bushing_zone, []).append(item)
        return {
            zone: self.normalize_zone(zone, items)
            for zone, items in sorted(by_zone.items())
        }
