"""Dedicated unit tests for nozzle_frame_ingest."""

from __future__ import annotations

import math
import unittest

from basalt_bushing_align.nozzle_frame_ingest import (
    NozzleFrameIngestor,
    NozzleReading,
    WatermarkPolicy,
    build_canonical_digest,
    canonical_sort_key,
)


def _reading(
    frame_id: str,
    zone: str = "Z01",
    tip: int = 1,
    ts_ms: int = 1_000,
    temp: float = 1380.0,
    tension: float = 2.4,
    speed: float = 18.0,
    is_plugged: bool = False,
    is_padding: bool = False,
    retracted: bool = False,
) -> NozzleReading:
    return NozzleReading(
        frame_id=frame_id,
        batch_key="b-1",
        bushing_zone=zone,
        tip_index=tip,
        event_ts_ms=ts_ms,
        melt_temp_c=temp,
        draw_tension_n=tension,
        draw_speed_mps=speed,
        is_plugged=is_plugged,
        is_padding=is_padding,
        retracted=retracted,
    )


class TestNozzleFrameIngest(unittest.TestCase):
    """Covers causal fencing, mask isolation, sentinel rejection, and canonical ordering."""

    def test_causal_watermark_fences_future_frames(self) -> None:
        ingestor = NozzleFrameIngestor()
        frames = [
            _reading("f-past", ts_ms=1_000, temp=1379.0),
            _reading("f-exact", ts_ms=2_000, temp=1380.0),
            _reading("f-future-1", ts_ms=2_001, temp=1490.0),
            _reading("f-future-2", ts_ms=5_000, temp=1500.0),
        ]
        batch = ingestor.ingest(frames, "b-wm", WatermarkPolicy(watermark_ts_ms=2_000), 1)
        self.assertEqual(batch.stats.active_count, 2)
        self.assertEqual(batch.stats.future_fenced_count, 2)
        self.assertEqual([r.frame_id for r in batch.active_readings], ["f-past", "f-exact"])

    def test_plugged_padding_and_sentinel_mask_isolation(self) -> None:
        ingestor = NozzleFrameIngestor()
        frames = [
            _reading("f-ok", temp=1381.5),
            _reading("f-pad", temp=0.0, is_padding=True),
            _reading("f-plug", temp=1900.0, is_plugged=True),
            _reading("f-sentinel", temp=-999.0),
            _reading("f-nan", temp=math.nan),
            _reading("f-neg-tens", temp=1380.0, tension=-0.5),
            _reading("f-retracted", temp=1380.0, retracted=True),
        ]
        batch = ingestor.ingest(frames, "b-mask", WatermarkPolicy(watermark_ts_ms=2_000), 1)
        self.assertEqual(batch.stats.active_count, 1)
        self.assertEqual(batch.stats.masked_count, 2)
        self.assertEqual(batch.stats.sentinel_filtered_count, 3)
        self.assertEqual(batch.stats.retracted_filtered_count, 1)
        self.assertEqual(batch.active_readings[0].frame_id, "f-ok")

    def test_canonical_sorting_and_digest_order_invariance(self) -> None:
        ingestor = NozzleFrameIngestor()
        base = [
            _reading("f-3", zone="Z02", tip=5, ts_ms=1010, temp=1381.0),
            _reading("f-1", zone="Z01", tip=1, ts_ms=1020, temp=1379.0),
            _reading("f-2", zone="Z01", tip=4, ts_ms=1005, temp=1380.2),
        ]
        policy = WatermarkPolicy(watermark_ts_ms=2_000)
        b_forward = ingestor.ingest(base, "b-ord", policy, 2)
        b_reverse = ingestor.ingest(list(reversed(base)), "b-ord", policy, 2)
        self.assertEqual(b_forward.canonical_digest, b_reverse.canonical_digest)
        self.assertEqual(
            [canonical_sort_key(r) for r in b_forward.active_readings],
            sorted(canonical_sort_key(r) for r in b_reverse.active_readings),
        )

    def test_duplicate_frame_id_deduplication(self) -> None:
        ingestor = NozzleFrameIngestor()
        frames = [
            _reading("dup-1", temp=1380.0),
            _reading("dup-1", temp=1380.0),
            _reading("uniq-2", temp=1381.0),
        ]
        batch = ingestor.ingest(frames, "b-dup", WatermarkPolicy(watermark_ts_ms=2_000), 1)
        self.assertEqual(batch.stats.active_count, 2)
        self.assertEqual(batch.stats.duplicate_filtered_count, 1)

    def test_strict_lateness_drop_rejects_expired_frames(self) -> None:
        ingestor = NozzleFrameIngestor(strict_lateness_drop=True)
        policy = WatermarkPolicy(watermark_ts_ms=10_000, max_lateness_ms=2_000)
        frames = [
            _reading("f-too-late", ts_ms=7_999, temp=1378.0),
            _reading("f-on-edge", ts_ms=8_000, temp=1380.0),
        ]
        batch = ingestor.ingest(frames, "b-late", policy, 1)
        self.assertEqual(batch.stats.late_dropped_count, 1)
        self.assertEqual(batch.stats.active_count, 1)
        self.assertEqual(batch.active_readings[0].frame_id, "f-on-edge")

    def test_partition_by_zone_and_summary_serialization(self) -> None:
        ingestor = NozzleFrameIngestor()
        frames = [
            _reading("f-z2", zone="Z02", tip=2),
            _reading("f-z1a", zone="Z01", tip=3),
            _reading("f-z1b", zone="Z01", tip=1),
        ]
        batch = ingestor.ingest(frames, "b-part", WatermarkPolicy(watermark_ts_ms=2_000), 1)
        grouped = ingestor.partition_by_zone(batch)
        self.assertEqual(list(grouped.keys()), ["Z01", "Z02"])
        self.assertEqual([r.tip_index for r in grouped["Z01"]], [1, 3])
        summary = batch.to_summary_dict()
        self.assertEqual(summary["stats"]["active_count"], 3)
        self.assertEqual(summary["zones_present"], ["Z01", "Z02"])

    def test_reading_roundtrip_and_digest_version_sensitivity(self) -> None:
        raw = _reading("f-rt", zone="Z03", tip=7, temp=1382.5, tension=2.35)
        rebuilt = NozzleReading.from_dict(raw.to_dict())
        self.assertEqual(raw, rebuilt)
        d1 = build_canonical_digest([rebuilt], calibration_version=1)
        d2 = build_canonical_digest([rebuilt], calibration_version=2)
        self.assertNotEqual(d1, d2)


if __name__ == "__main__":
    unittest.main()
