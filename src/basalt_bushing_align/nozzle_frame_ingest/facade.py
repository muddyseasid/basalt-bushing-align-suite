"""Ingestion facade enforcing causal watermark fences, mask isolation, and canonical order."""

from __future__ import annotations

import hashlib
import math
from typing import Iterable

from .schemas import IngestStats, IngestedBatch, NozzleReading, WatermarkPolicy


def canonical_sort_key(reading: NozzleReading) -> tuple[str, int, int, str]:
    """Return deterministic canonical ordering key independent of arrival order."""
    return (
        reading.bushing_zone,
        reading.tip_index,
        reading.event_ts_ms,
        reading.frame_id,
    )


def sample_identity(reading: NozzleReading) -> tuple[str, int, int, str]:
    """Return the physical-sample identity used for cross-batch deduplication.

    A reading's identity is its sampling round (``sample_key``, defaulting to
    ``batch_key``) plus the physical tip and event timestamp. ``frame_id`` is
    deliberately excluded: re-wrapped frames of the same physical sample must
    not be counted twice when a batch is mixed or retried.
    """
    round_key = reading.sample_key or reading.batch_key
    return (round_key, reading.tip_index, reading.event_ts_ms, reading.bushing_zone)


def build_canonical_digest(
    readings: Iterable[NozzleReading],
    calibration_version: int,
) -> str:
    """Compute a deterministic SHA-256 fingerprint over canonical active readings."""
    ordered = sorted(readings, key=canonical_sort_key)
    hasher = hashlib.sha256()
    hasher.update(f"ver={calibration_version};".encode("utf-8"))
    for item in ordered:
        token = (
            f"{item.bushing_zone}|{item.tip_index}|{item.event_ts_ms}|"
            f"{item.frame_id}|{item.melt_temp_c:.12g}|"
            f"{item.draw_tension_n:.12g}|{item.draw_speed_mps:.12g};"
        )
        hasher.update(token.encode("utf-8"))
    return hasher.hexdigest()


class NozzleFrameIngestor:
    """Filters, deduplicates, and canonically orders basalt bushing thermocouple frames."""

    def __init__(self, strict_lateness_drop: bool = False) -> None:
        self._strict_lateness_drop = strict_lateness_drop

    @staticmethod
    def _is_non_finite(reading: NozzleReading) -> bool:
        return not (
            math.isfinite(reading.melt_temp_c)
            and math.isfinite(reading.draw_tension_n)
            and math.isfinite(reading.draw_speed_mps)
        )

    @staticmethod
    def _is_sentinel_or_out_of_range(
        reading: NozzleReading,
        policy: WatermarkPolicy,
    ) -> bool:
        if reading.melt_temp_c <= policy.sentinel_temp_cutoff_c:
            return True
        if reading.melt_temp_c < policy.min_valid_temp_c:
            return True
        if reading.melt_temp_c > policy.max_valid_temp_c:
            return True
        if reading.draw_tension_n < policy.min_valid_tension_n:
            return True
        if reading.draw_speed_mps < 0.0 or reading.draw_speed_mps > policy.max_valid_speed_mps:
            return True
        return False

    def ingest(
        self,
        readings: Iterable[NozzleReading],
        batch_key: str,
        policy: WatermarkPolicy,
        calibration_version: int = 1,
        zone: str | None = None,
    ) -> IngestedBatch:
        """Apply causal watermark fence, mask isolation, sentinel rejection, and canonical sort.

        When ``zone`` is supplied, readings belonging to other bushing zones are excluded and
        counted in ``cross_zone_filtered_count``. Zone-scoped reporting therefore contributes
        exactly the same samples as a mixed batch for that zone.
        """
        raw_list = list(readings)
        active_by_id: dict[str, NozzleReading] = {}

        masked_count = 0
        future_fenced_count = 0
        late_dropped_count = 0
        sentinel_filtered_count = 0
        duplicate_filtered_count = 0
        retracted_filtered_count = 0
        timeout_filtered_count = 0
        cross_zone_filtered_count = 0

        min_allowed_ts = policy.watermark_ts_ms - policy.max_lateness_ms

        for item in raw_list:
            if item.retracted:
                retracted_filtered_count += 1
                continue
            if item.is_timeout:
                timeout_filtered_count += 1
                continue
            if zone is not None and item.bushing_zone != zone:
                cross_zone_filtered_count += 1
                continue
            if item.is_padding or item.is_plugged:
                masked_count += 1
                continue
            if self._is_non_finite(item) or self._is_sentinel_or_out_of_range(item, policy):
                sentinel_filtered_count += 1
                continue
            if item.event_ts_ms > policy.watermark_ts_ms:
                future_fenced_count += 1
                continue
            if self._strict_lateness_drop and item.event_ts_ms < min_allowed_ts:
                late_dropped_count += 1
                continue
            if item.frame_id in active_by_id:
                duplicate_filtered_count += 1
                continue
            stamped = NozzleReading(
                frame_id=item.frame_id,
                batch_key=batch_key,
                bushing_zone=item.bushing_zone,
                tip_index=item.tip_index,
                event_ts_ms=item.event_ts_ms,
                melt_temp_c=item.melt_temp_c,
                draw_tension_n=item.draw_tension_n,
                draw_speed_mps=item.draw_speed_mps,
                is_plugged=False,
                is_padding=False,
                calibration_version=calibration_version,
                retracted=False,
                is_timeout=False,
                sample_key=item.sample_key,
            )
            active_by_id[item.frame_id] = stamped

        ordered = tuple(sorted(active_by_id.values(), key=canonical_sort_key))
        zones = tuple(sorted({r.bushing_zone for r in ordered}))
        digest = build_canonical_digest(ordered, calibration_version)

        stats = IngestStats(
            raw_count=len(raw_list),
            active_count=len(ordered),
            masked_count=masked_count,
            future_fenced_count=future_fenced_count,
            late_dropped_count=late_dropped_count,
            sentinel_filtered_count=sentinel_filtered_count,
            duplicate_filtered_count=duplicate_filtered_count,
            retracted_filtered_count=retracted_filtered_count,
            timeout_filtered_count=timeout_filtered_count,
            cross_zone_filtered_count=cross_zone_filtered_count,
        )
        return IngestedBatch(
            batch_key=batch_key,
            calibration_version=calibration_version,
            watermark_ts_ms=policy.watermark_ts_ms,
            active_readings=ordered,
            stats=stats,
            canonical_digest=digest,
            zones_present=zones,
        )

    def partition_by_zone(
        self,
        batch: IngestedBatch,
    ) -> dict[str, tuple[NozzleReading, ...]]:
        """Group canonical active readings by bushing zone while preserving canonical order."""
        grouped: dict[str, list[NozzleReading]] = {}
        for reading in batch.active_readings:
            grouped.setdefault(reading.bushing_zone, []).append(reading)
        return {zone: tuple(items) for zone, items in sorted(grouped.items())}
