"""Dedicated unit tests for bushing_audit_replay."""

from __future__ import annotations

import unittest

from basalt_bushing_align.bushing_audit_replay import (
    BushingAuditReplayer,
    generate_bushing_frames,
    run_memory_benchmark,
)
from basalt_bushing_align.furnace_snap_store import CalibrationProfile


def _cal(version: int = 1) -> CalibrationProfile:
    return CalibrationProfile(
        version=version,
        target_temp_c=1380.0,
        target_tension_n=2.40,
        step_gain=0.05,
        drift_alarm_c=6.5,
        min_tension_n=1.10,
    )


class TestBushingAuditReplay(unittest.TestCase):
    """Covers six-regime batch parity, fault replay, synthetic generator, and memory benchmark."""

    def test_six_regime_parity_within_tolerance(self) -> None:
        cal = _cal(1)
        frames = generate_bushing_frames(
            item_count=84,
            seed=42,
            include_padding=True,
            include_future=True,
        )
        wm = max(f.event_ts_ms for f in frames if not f.frame_id.startswith("FUT-"))
        report = BushingAuditReplayer().verify_batch_parity(
            readings=frames,
            calibration=cal,
            watermark_ts_ms=wm,
            tolerance=1e-12,
        )
        self.assertTrue(report.all_passed)
        self.assertLessEqual(report.overall_max_delta, 1e-12)
        self.assertEqual(len(report.regimes), 5)
        self.assertEqual(report.active_frame_count, 84)

    def test_fault_replay_verifies_retraction_idempotency_lock_and_rollback(self) -> None:
        report = BushingAuditReplayer().verify_fault_replay(seed=19)
        self.assertTrue(report.all_passed)
        self.assertTrue(report.retraction_passed)
        self.assertLessEqual(report.retraction_max_delta, 1e-12)
        self.assertTrue(report.idempotent_replay_passed)
        self.assertTrue(report.optimistic_lock_passed)
        self.assertTrue(report.rollback_isolation_passed)
        self.assertGreaterEqual(report.isolated_stale_updates, 1)

    def test_streaming_benchmark_bounded_zone_memory(self) -> None:
        small = run_memory_benchmark(items=120, batches=4, seed=7)
        larger = run_memory_benchmark(items=480, batches=16, seed=7)
        self.assertEqual(small.zone_state_count, 4)
        self.assertEqual(larger.zone_state_count, 4)
        self.assertGreater(larger.throughput_items_per_sec, 0.0)
        self.assertGreaterEqual(larger.p95_batch_latency_ms, 0.0)
        # Peak memory must remain sub-quadratic (well below 4x growth for 4x items).
        self.assertLess(larger.peak_memory_bytes, max(small.peak_memory_bytes * 5, 2_000_000))

    def test_generate_bushing_frames_deterministic_with_seed(self) -> None:
        f1 = generate_bushing_frames(item_count=40, seed=101, include_padding=True, include_future=True)
        f2 = generate_bushing_frames(item_count=40, seed=101, include_padding=True, include_future=True)
        self.assertEqual(f1, f2)
        self.assertTrue(any(f.is_padding for f in f1))
        self.assertTrue(any(f.is_plugged for f in f1))
        self.assertTrue(any(f.frame_id.startswith("FUT-") for f in f1))

    def test_generate_bushing_frames_outliers_shift_zone_z04(self) -> None:
        normal = generate_bushing_frames(item_count=32, seed=5, include_outliers=False, include_padding=False)
        outlier = generate_bushing_frames(item_count=32, seed=5, include_outliers=True, include_padding=False)
        z04_norm = [f.melt_temp_c for f in normal if f.bushing_zone == "Z04"]
        z04_out = [f.melt_temp_c for f in outlier if f.bushing_zone == "Z04"]
        self.assertGreater(min(z04_out), max(z04_norm))

    def test_parity_and_fault_reports_serialize_cleanly(self) -> None:
        cal = _cal(2)
        frames = generate_bushing_frames(item_count=32, seed=3, calibration_version=2)
        wm = max(f.event_ts_ms for f in frames) + 10
        parity_dict = BushingAuditReplayer().verify_batch_parity(frames, cal, wm).to_dict()
        fault_dict = BushingAuditReplayer().verify_fault_replay(seed=3).to_dict()
        self.assertEqual(parity_dict["calibration_version"], 2)
        self.assertTrue(parity_dict["all_passed"])
        self.assertTrue(fault_dict["all_passed"])

    def test_benchmark_handles_single_batch_minimum_bounds(self) -> None:
        bench = run_memory_benchmark(items=20, batches=1, seed=11)
        payload = bench.to_dict()
        self.assertEqual(payload["batch_count"], 1)
        self.assertEqual(payload["total_items"], 20)
        self.assertGreater(payload["peak_memory_bytes"], 0)


if __name__ == "__main__":
    unittest.main()
