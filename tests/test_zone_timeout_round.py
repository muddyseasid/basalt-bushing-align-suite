"""Tests for zone-scoped reporting, timeout exclusion, split/retry parity, and window decisions."""

from __future__ import annotations

import dataclasses
import random
import tempfile
import unittest
from pathlib import Path

from basalt_bushing_align.bushing_audit_replay import generate_bushing_frames
from basalt_bushing_align.bushing_tree_fold import BushingTreeFolder
from basalt_bushing_align.draw_rate_accum import DrawRateAccumulator, DrawWindowPolicy
from basalt_bushing_align.furnace_snap_store import FurnaceSnapStore
from basalt_bushing_align.melt_offset_norm import MeltOffsetNormalizer
from basalt_bushing_align.nozzle_frame_ingest import (
    NozzleFrameIngestor,
    NozzleReading,
    WatermarkPolicy,
)
from basalt_bushing_align.workflow import BushingAlignmentWorkflow

ZONES = ("Z01", "Z02", "Z03", "Z04")


def _frames(seed: int = 21, count: int = 40) -> list[NozzleReading]:
    return generate_bushing_frames(item_count=count, seed=seed, include_padding=False)


def _watermark(frames: list[NozzleReading]) -> int:
    return max(f.event_ts_ms for f in frames) + 10


def _speeds(workflow: BushingAlignmentWorkflow) -> dict[str, float]:
    return dict(
        workflow.current_snapshot()["draw_accumulator"]["zone_draw_speeds_mps"]
    )


def _run(chunks: list[list[NozzleReading]], frames: list[NozzleReading]) -> dict[str, float]:
    wf = BushingAlignmentWorkflow(":memory:")
    wm = _watermark(frames)
    try:
        for idx, chunk in enumerate(chunks):
            wf.ingest_and_align(
                chunk, f"chunk-{idx}", wm, round_key="R1",
                expected_zones=ZONES, now_ts_ms=wm,
            )
        return _speeds(wf)
    finally:
        wf.close()


class TestTimeoutExclusion(unittest.TestCase):
    """堵孔、填充值与超时读数都不计入牵伸。"""

    def test_timeout_reading_excluded_at_ingest(self) -> None:
        frames = _frames(count=8) + [
            NozzleReading(
                "T-out", "b", "Z01", 999, 10_000, 2000.0, 99.0, 90.0, is_timeout=True
            )
        ]
        batch = NozzleFrameIngestor().ingest(
            frames, "t", WatermarkPolicy(watermark_ts_ms=_watermark(frames)), 1
        )
        self.assertEqual(batch.stats.timeout_filtered_count, 1)
        self.assertNotIn("T-out", [r.frame_id for r in batch.active_readings])
        self.assertEqual(batch.stats.excluded_count, 1)

    def test_timeout_excluded_from_fold_and_norm(self) -> None:
        frames = _frames(count=12)
        timed_out = NozzleReading(
            "T-out", "b", frames[0].bushing_zone, 0, frames[0].event_ts_ms,
            5000.0, 99.0, 90.0, is_timeout=True,
        )
        clean = NozzleFrameIngestor().ingest(
            frames, "c", WatermarkPolicy(watermark_ts_ms=_watermark(frames)), 1
        )
        dirty = NozzleFrameIngestor().ingest(
            frames + [timed_out], "d", WatermarkPolicy(watermark_ts_ms=_watermark(frames)), 1
        )
        folder_clean = BushingTreeFolder(1)
        folder_dirty = BushingTreeFolder(1)
        fold_clean = folder_clean.fold_readings(clean.active_readings)
        fold_dirty = folder_dirty.fold_readings(dirty.active_readings)
        for zone in fold_clean:
            self.assertAlmostEqual(
                fold_clean[zone].mean_temp_c, fold_dirty[zone].mean_temp_c, delta=1e-12
            )
        norm_clean = MeltOffsetNormalizer().normalize_zone(frames[0].bushing_zone, frames)
        norm_dirty = MeltOffsetNormalizer().normalize_zone(
            frames[0].bushing_zone, frames + [timed_out]
        )
        self.assertEqual(norm_clean.count, norm_dirty.count)
        self.assertAlmostEqual(norm_clean.mean_c, norm_dirty.mean_c, delta=1e-12)

    def test_timeout_does_not_affect_draw_speed(self) -> None:
        frames = _frames(count=24)
        wm = _watermark(frames)
        wf_clean = BushingAlignmentWorkflow(":memory:")
        wf_dirty = BushingAlignmentWorkflow(":memory:")
        timed_out = [
            NozzleReading(
                f"TO-{i}", "b", z, 9000 + i, wm - 5, 1900.0, 50.0, 80.0, is_timeout=True
            )
            for i, z in enumerate(ZONES)
        ]
        try:
            wf_clean.ingest_and_align(frames, "k", wm, apply_draw_step=False)
            wf_dirty.ingest_and_align(frames + timed_out, "k", wm, apply_draw_step=False)
            self.assertEqual(
                wf_clean.current_snapshot()["fold_snapshot"]["fold_digest"],
                wf_dirty.current_snapshot()["fold_snapshot"]["fold_digest"],
            )
        finally:
            wf_clean.close()
            wf_dirty.close()

    def test_timeout_dict_spellings_and_roundtrip(self) -> None:
        payload = {
            "frame_id": "x", "bushing_zone": "Z01", "tip_index": 1,
            "event_ts_ms": 1, "melt_temp_c": 1380.0, "draw_tension_n": 2.4,
            "timed_out": True,
        }
        reading = NozzleReading.from_dict(payload)
        self.assertTrue(reading.is_timeout)
        self.assertTrue(reading.to_dict()["is_timeout"])


class TestZoneScopedReporting(unittest.TestCase):
    """现有接口按温区统计，分区上报与整批一致。"""

    def test_zone_ingest_matches_mixed_batch_for_that_zone(self) -> None:
        frames = _frames(count=40)
        wm = _watermark(frames)
        ingestor = NozzleFrameIngestor()
        mixed = ingestor.ingest(frames, "m", WatermarkPolicy(watermark_ts_ms=wm), 1)
        for zone in ZONES:
            scoped = ingestor.ingest(
                frames, "m", WatermarkPolicy(watermark_ts_ms=wm), 1, zone=zone
            )
            expected = [r for r in mixed.active_readings if r.bushing_zone == zone]
            self.assertEqual(
                [r.frame_id for r in scoped.active_readings],
                [r.frame_id for r in expected],
            )
            self.assertGreater(scoped.stats.cross_zone_filtered_count, 0)
            self.assertEqual(len(scoped.active_readings), len(expected))

    def test_zone_scoped_norm_matches_mixed(self) -> None:
        frames = _frames(count=32)
        wm = _watermark(frames)
        ingestor = NozzleFrameIngestor()
        mixed = ingestor.ingest(frames, "m", WatermarkPolicy(watermark_ts_ms=wm), 1)
        mixed_profiles = MeltOffsetNormalizer().normalize_batch(mixed)
        for zone in ZONES:
            scoped = ingestor.ingest(
                frames, "m", WatermarkPolicy(watermark_ts_ms=wm), 1, zone=zone
            )
            scoped_profile = MeltOffsetNormalizer().normalize_zone(
                zone, scoped.active_readings
            )
            self.assertAlmostEqual(
                scoped_profile.mean_c, mixed_profiles[zone].mean_c, delta=1e-12
            )
            self.assertAlmostEqual(
                scoped_profile.variance_c2, mixed_profiles[zone].variance_c2, delta=1e-12
            )

    def test_normalize_zone_ignores_other_zones_in_list(self) -> None:
        frames = _frames(count=16)
        profile = MeltOffsetNormalizer().normalize_zone("Z01", frames)
        only_z01 = [f for f in frames if f.bushing_zone == "Z01"]
        self.assertEqual(profile.count, len(only_z01))


class TestDrawParityAcrossDelivery(unittest.TestCase):
    """同一次采样的读数分批、混送或乱序到齐后，分区牵伸要和整批一致。"""

    def test_split_by_zone_reversed_matches_whole(self) -> None:
        frames = _frames()
        whole = _run([frames], frames)
        by_zone: dict[str, list[NozzleReading]] = {}
        for item in frames:
            by_zone.setdefault(item.bushing_zone, []).append(item)
        split = _run([by_zone[z] for z in reversed(ZONES)], frames)
        for zone in whole:
            self.assertAlmostEqual(whole[zone], split[zone], delta=1e-15)

    def test_single_frame_shuffled_matches_whole(self) -> None:
        frames = _frames()
        whole = _run([frames], frames)
        shuffled = list(frames)
        random.Random(7).shuffle(shuffled)
        split = _run([[item] for item in shuffled], frames)
        for zone in whole:
            self.assertAlmostEqual(whole[zone], split[zone], delta=1e-15)

    def test_micro_batch_and_shards_match_whole(self) -> None:
        frames = _frames(count=60)
        whole = _run([frames], frames)
        micro = _run([frames[i : i + 7] for i in range(0, len(frames), 7)], frames)
        shards = _run([frames[k::3] for k in range(3)], frames)
        for zone in whole:
            self.assertAlmostEqual(whole[zone], micro[zone], delta=1e-15)
            self.assertAlmostEqual(whole[zone], shards[zone], delta=1e-15)

    def test_per_zone_sample_counts_match_whole_batch(self) -> None:
        frames = _frames(count=40)
        wf = BushingAlignmentWorkflow(":memory:")
        wm = _watermark(frames)
        try:
            wf.ingest_and_align(frames, "whole", wm, apply_draw_step=False)
            snap = wf.current_snapshot()
            self.assertEqual(
                snap["fold_snapshot"]["total_active_count"], len(frames)
            )
            for zone, state in snap["fold_snapshot"]["zones"].items():
                self.assertEqual(state["count"], sum(1 for f in frames if f.bushing_zone == zone))
        finally:
            wf.close()


class TestOncePerZoneAdjustment(unittest.TestCase):
    """并发重试或重启续报时，每区的调速只生效一次。"""

    def test_retry_same_batch_key_is_idempotent(self) -> None:
        frames = _frames(count=24)
        wm = _watermark(frames)
        wf = BushingAlignmentWorkflow(":memory:")
        try:
            first = wf.ingest_and_align(frames, "b-1", wm)
            after_first = _speeds(wf)
            replay = wf.ingest_and_align(frames, "b-1", wm)
            self.assertTrue(replay["idempotent_replay"])
            self.assertEqual(after_first, _speeds(wf))
            self.assertFalse(first["idempotent_replay"])
        finally:
            wf.close()

    def test_new_batch_key_resubmitting_same_samples_does_not_reapply(self) -> None:
        frames = _frames(count=24)
        wm = _watermark(frames)
        wf = BushingAlignmentWorkflow(":memory:")
        try:
            wf.ingest_and_align(frames, "b-1", wm, round_key="R")
            after_first = _speeds(wf)
            retry = wf.ingest_and_align(frames, "b-1-retry", wm, round_key="R")
            self.assertEqual(after_first, _speeds(wf))
            self.assertEqual(retry["commit"]["active_count"], len(frames))
            self.assertEqual(retry["draw_step"]["applied_zones"], [])
        finally:
            wf.close()

    def test_restart_continuation_converges_and_replay_is_inert(self) -> None:
        frames = _frames(count=40)
        wm = _watermark(frames)
        whole_wf = BushingAlignmentWorkflow(":memory:")
        whole_wf.ingest_and_align(frames, "whole", wm, round_key="R", expected_zones=ZONES, now_ts_ms=wm)
        whole = _speeds(whole_wf)
        whole_wf.close()

        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "draw.db"
            first = BushingAlignmentWorkflow(str(db))
            first.ingest_and_align(
                frames[:20], "a", wm, round_key="R", expected_zones=ZONES, now_ts_ms=wm
            )
            first.close()

            resumed = BushingAlignmentWorkflow(str(db))
            try:
                resumed.ingest_and_align(
                    frames[20:], "b", wm, round_key="R", expected_zones=ZONES, now_ts_ms=wm
                )
                resumed_speeds = _speeds(resumed)
                for zone in whole:
                    self.assertAlmostEqual(whole[zone], resumed_speeds[zone], delta=1e-15)
                replay = resumed.ingest_and_align(
                    frames[:20], "a-replay", wm, round_key="R",
                    expected_zones=ZONES, now_ts_ms=wm,
                )
                self.assertEqual(replay["draw_step"]["applied_zones"], [])
                self.assertEqual(resumed_speeds, _speeds(resumed))
            finally:
                resumed.close()

    def test_concurrent_retry_claims_zone_once(self) -> None:
        store = FurnaceSnapStore(":memory:")
        try:
            changed, unchanged = store.record_zone_applications(
                calibration_version=1, batch_key="R", step_index=1,
                zone_speeds={"Z01": 18.1}, zone_bases={"Z01": 18.0},
            )
            self.assertEqual(changed, {"Z01": 18.1})
            self.assertEqual(unchanged, {})

            changed2, unchanged2 = store.record_zone_applications(
                calibration_version=1, batch_key="R", step_index=1,
                zone_speeds={"Z01": 18.1}, zone_bases={"Z01": 18.0},
            )
            self.assertEqual(changed2, {})
            self.assertEqual(unchanged2, {"Z01": 18.1})
            step, speeds = store.load_draw_speed_state(1)
            self.assertEqual(step, 1)
            self.assertEqual(speeds, {"Z01": 18.1})
        finally:
            store.close()

    def test_speed_state_survives_reopen(self) -> None:
        frames = _frames(count=20)
        wm = _watermark(frames)
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "s.db"
            wf = BushingAlignmentWorkflow(str(db))
            wf.ingest_and_align(frames, "b", wm)
            before = _speeds(wf)
            wf.close()
            reopened = BushingAlignmentWorkflow(str(db))
            try:
                self.assertEqual(_speeds(reopened), before)
            finally:
                reopened.close()


class TestDrawWindowDecision(unittest.TestCase):
    """先调能赶上调速窗口，邻区未齐时可能拉大速差，由系统决定并返回理由。"""

    def _hot_zone_frames(self) -> dict[str, list[NozzleReading]]:
        frames = _frames(count=40)
        adjusted = [
            dataclasses.replace(f, melt_temp_c=f.melt_temp_c + 5.0)
            if f.bushing_zone == "Z04"
            else f
            for f in frames
        ]
        by_zone: dict[str, list[NozzleReading]] = {}
        for item in adjusted:
            by_zone.setdefault(item.bushing_zone, []).append(item)
        return by_zone

    def test_waits_when_neighbours_missing_and_spread_would_grow(self) -> None:
        by_zone = self._hot_zone_frames()
        wm = _watermark(sum(by_zone.values(), []))
        wf = BushingAlignmentWorkflow(
            ":memory:",
            window_policy=DrawWindowPolicy(window_budget_ms=4000, max_spread_mps=0.001),
        )
        try:
            result = wf.ingest_and_align(
                by_zone["Z04"], "s1", wm, round_key="R",
                expected_zones=ZONES, now_ts_ms=wm,
            )
            decision = result["draw_decisions"]["Z04"]
            self.assertEqual(decision["action"], "wait")
            self.assertEqual(decision["reason_code"], "await_neighbor_zones_exceed_spread")
            self.assertIn("Z01", decision["pending_neighbor_zones"])
            self.assertTrue(decision["reason"])
            self.assertIsNone(result["draw_step"])
        finally:
            wf.close()

    def test_applies_when_window_is_expiring_even_if_neighbours_missing(self) -> None:
        by_zone = self._hot_zone_frames()
        wm = _watermark(sum(by_zone.values(), []))
        wf = BushingAlignmentWorkflow(
            ":memory:",
            window_policy=DrawWindowPolicy(window_budget_ms=4000, max_spread_mps=0.001),
        )
        try:
            result = wf.ingest_and_align(
                by_zone["Z04"], "s1", wm, round_key="R",
                expected_zones=ZONES, now_ts_ms=wm + 5000,
            )
            decision = result["draw_decisions"]["Z04"]
            self.assertEqual(decision["action"], "apply")
            self.assertEqual(decision["reason_code"], "window_expiring_apply_now")
            self.assertTrue(decision["reason"])
            self.assertIn("Z04", result["draw_step"]["applied_zones"])
        finally:
            wf.close()

    def test_applies_immediately_when_all_neighbours_present(self) -> None:
        frames = _frames(count=40)
        wm = _watermark(frames)
        wf = BushingAlignmentWorkflow(
            ":memory:",
            window_policy=DrawWindowPolicy(window_budget_ms=4000),
        )
        try:
            result = wf.ingest_and_align(
                frames, "all", wm, round_key="R",
                expected_zones=ZONES, now_ts_ms=wm,
            )
            for zone in result["draw_decisions"]:
                self.assertEqual(result["draw_decisions"][zone]["action"], "apply")
                self.assertTrue(result["draw_decisions"][zone]["reason"])
        finally:
            wf.close()

    def test_decision_reports_remaining_window_and_spread(self) -> None:
        by_zone = self._hot_zone_frames()
        wm = _watermark(sum(by_zone.values(), []))
        wf = BushingAlignmentWorkflow(
            ":memory:",
            window_policy=DrawWindowPolicy(window_budget_ms=4000, max_spread_mps=0.001),
        )
        try:
            result = wf.ingest_and_align(
                by_zone["Z04"], "s1", wm, round_key="R",
                expected_zones=ZONES, now_ts_ms=wm + 370,
            )
            decision = result["draw_decisions"]["Z04"]
            earliest = min(f.event_ts_ms for f in by_zone["Z04"])
            expected_remaining = max(0, 4000 - ((wm + 370) - earliest))
            self.assertEqual(decision["window_remaining_ms"], expected_remaining)
            self.assertGreater(decision["window_remaining_ms"], 0)
            self.assertGreaterEqual(decision["projected_spread_mps"], 0.0)
        finally:
            wf.close()

    def test_disabled_policy_applies_with_reason(self) -> None:
        by_zone = self._hot_zone_frames()
        wm = _watermark(sum(by_zone.values(), []))
        wf = BushingAlignmentWorkflow(
            ":memory:", window_policy=DrawWindowPolicy(window_budget_ms=0)
        )
        try:
            result = wf.ingest_and_align(
                by_zone["Z04"], "s1", wm, round_key="R",
                expected_zones=ZONES, now_ts_ms=wm,
            )
            decision = result["draw_decisions"]["Z04"]
            self.assertEqual(decision["action"], "apply")
            self.assertEqual(decision["reason_code"], "window_policy_disabled")
        finally:
            wf.close()


if __name__ == "__main__":
    unittest.main()
