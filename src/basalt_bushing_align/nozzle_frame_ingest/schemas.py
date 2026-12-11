"""Public data contracts for basalt bushing nozzle thermocouple frame ingestion."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True, slots=True)
class NozzleReading:
    """Single thermocouple and draw-tension reading from a platinum-rhodium bushing tip."""

    frame_id: str
    batch_key: str
    bushing_zone: str
    tip_index: int
    event_ts_ms: int
    melt_temp_c: float
    draw_tension_n: float
    draw_speed_mps: float
    is_plugged: bool = False
    is_padding: bool = False
    calibration_version: int = 1
    retracted: bool = False
    # Trailing fields keep the historical positional constructor signature intact.
    is_timeout: bool = False
    sample_key: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialize reading to a JSON-compatible dictionary."""
        return {
            "frame_id": self.frame_id,
            "batch_key": self.batch_key,
            "bushing_zone": self.bushing_zone,
            "tip_index": self.tip_index,
            "event_ts_ms": self.event_ts_ms,
            "melt_temp_c": self.melt_temp_c,
            "draw_tension_n": self.draw_tension_n,
            "draw_speed_mps": self.draw_speed_mps,
            "is_plugged": self.is_plugged,
            "is_padding": self.is_padding,
            "is_timeout": self.is_timeout,
            "calibration_version": self.calibration_version,
            "retracted": self.retracted,
            "sample_key": self.sample_key,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> NozzleReading:
        """Construct a NozzleReading from a validated mapping.

        Several field spellings are accepted for timed-out sensor readings so that
        gateways using ``timed_out`` / ``is_stale`` / ``timeout`` remain compatible.
        Sampling-round identifiers are likewise accepted as ``sample_key`` / ``sample_id``.
        """
        timeout_value = payload.get(
            "is_timeout",
            payload.get(
                "timed_out",
                payload.get("is_stale", payload.get("timeout", False)),
            ),
        )
        sample_value = payload.get("sample_key", payload.get("sample_id", ""))
        return cls(
            frame_id=str(payload["frame_id"]),
            batch_key=str(payload.get("batch_key", "default-batch")),
            bushing_zone=str(payload["bushing_zone"]),
            tip_index=int(payload["tip_index"]),
            event_ts_ms=int(payload["event_ts_ms"]),
            melt_temp_c=float(payload["melt_temp_c"]),
            draw_tension_n=float(payload["draw_tension_n"]),
            draw_speed_mps=float(payload.get("draw_speed_mps", 18.0)),
            is_plugged=bool(payload.get("is_plugged", False)),
            is_padding=bool(payload.get("is_padding", False)),
            is_timeout=bool(timeout_value),
            calibration_version=int(payload.get("calibration_version", 1)),
            retracted=bool(payload.get("retracted", False)),
            sample_key=str(sample_value or ""),
        )


@dataclass(frozen=True, slots=True)
class WatermarkPolicy:
    """Causal event-time fence and physical sensor bounds for ingestion."""

    watermark_ts_ms: int
    max_lateness_ms: int = 60_000
    min_valid_temp_c: float = 800.0
    max_valid_temp_c: float = 1e12
    min_valid_tension_n: float = 0.0
    max_valid_speed_mps: float = 120.0
    sentinel_temp_cutoff_c: float = -500.0
    # Phase-2 hook: reserved slot packing alignment toggle for mixed dynamic micro-batches.
    enable_compact_slot_packing: bool = False


@dataclass(frozen=True, slots=True)
class IngestStats:
    """Audit counters describing how raw frames were classified during ingestion."""

    raw_count: int
    active_count: int
    masked_count: int
    future_fenced_count: int
    late_dropped_count: int
    sentinel_filtered_count: int
    duplicate_filtered_count: int
    retracted_filtered_count: int
    timeout_filtered_count: int = 0
    cross_zone_filtered_count: int = 0

    @property
    def excluded_count(self) -> int:
        """Total readings excluded from draw-rate contribution."""
        return (
            self.masked_count
            + self.future_fenced_count
            + self.late_dropped_count
            + self.sentinel_filtered_count
            + self.duplicate_filtered_count
            + self.retracted_filtered_count
            + self.timeout_filtered_count
            + self.cross_zone_filtered_count
        )


@dataclass(frozen=True, slots=True)
class IngestedBatch:
    """Deterministically ordered, causally fenced, mask-isolated micro-batch."""

    batch_key: str
    calibration_version: int
    watermark_ts_ms: int
    active_readings: tuple[NozzleReading, ...]
    stats: IngestStats
    canonical_digest: str
    zones_present: tuple[str, ...] = field(default_factory=tuple)

    def to_summary_dict(self) -> dict[str, Any]:
        """Return compact JSON summary without dumping raw frame payloads."""
        return {
            "batch_key": self.batch_key,
            "calibration_version": self.calibration_version,
            "watermark_ts_ms": self.watermark_ts_ms,
            "zones_present": list(self.zones_present),
            "canonical_digest": self.canonical_digest,
            "stats": {
                "raw_count": self.stats.raw_count,
                "active_count": self.stats.active_count,
                "masked_count": self.stats.masked_count,
                "future_fenced_count": self.stats.future_fenced_count,
                "late_dropped_count": self.stats.late_dropped_count,
                "sentinel_filtered_count": self.stats.sentinel_filtered_count,
                "duplicate_filtered_count": self.stats.duplicate_filtered_count,
                "retracted_filtered_count": self.stats.retracted_filtered_count,
                "timeout_filtered_count": self.stats.timeout_filtered_count,
                "cross_zone_filtered_count": self.stats.cross_zone_filtered_count,
                "excluded_count": self.stats.excluded_count,
            },
        }
