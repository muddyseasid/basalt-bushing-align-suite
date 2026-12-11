"""Dedicated unit tests for draw_rate_accum."""

from __future__ import annotations

import unittest

from basalt_bushing_align.bushing_tree_fold import BushingTreeFolder
from basalt_bushing_align.draw_rate_accum import DrawAccumConfig, DrawRateAccumulator
from basalt_bushing_align.furnace_snap_store import CalibrationProfile
from basalt_bushing_align.nozzle_frame_ingest import NozzleReading


def _cal(version: int = 1, target_temp: float = 1380.0, gain: float = 0.05) -> CalibrationProfile:
    return CalibrationProfile(
        version=version,
        target_temp_c=target_temp,
        target_tension_n=2.40,
        step_gain=gain,
        drift_alarm_c=6.5,
        min_tension_n=1.10,
    )


def _frames() -> list[NozzleReading]:
    return [
        NozzleReading("g1", "b", "Z01", 1, 1000, 1383.2, 2.20, 18.0),
        NozzleReading("g2", "b", "Z01", 2, 1010, 1381.4, 2.35, 18.1),
        NozzleReading("g3", "b", "Z02", 1, 1020, 1377.5, 2.60, 17.9),
        NozzleReading("g4", "b", "Z02", 2, 1030, 1378.8, 2.50, 18.0),
        NozzleReading("g5", "b", "Z01", 3, 1040, 1382.0, 2.25, 18.2),
        NozzleReading("g6", "b", "Z02", 3, 1050, 1379.1, 2.45, 18.0),
    ]


class TestDrawRateAccum(unittest.TestCase):
    """Covers micro-batch gradient parity, norm clipping, decay schedule, and version isolation."""

    def test_single_vs_full_micro_batch_accumulation_equivalence(self) -> None:
        cal = _cal(1)
        frames = _frames()
        folder = BushingTreeFolder(1)

        acc_full = DrawRateAccumulator(cal)
        acc_full.accumulate_zones(folder.fold_readings(frames), cal)
        res_full = acc_full.apply_step()

        acc_single = DrawRateAccumulator(cal)
        for item in frames:
            acc_single.accumulate_zones(folder.fold_readings([item]), cal)
        res_single = acc_single.apply_step()

        for zone in ("Z01", "Z02"):
            self.assertAlmostEqual(
                res_full.zone_gradients[zone],
                res_single.zone_gradients[zone],
                delta=1e-13,
            )
            self.assertAlmostEqual(
                res_full.zone_draw_speeds_mps[zone],
                res_single.zone_draw_speeds_mps[zone],
                delta=1e-13,
            )

    def test_l2_norm_clipping_bounds_extreme_gradients(self) -> None:
        cal = _cal(1, target_temp=1380.0, gain=0.1)
        cfg = DrawAccumConfig(max_grad_norm=0.5)
        acc = DrawRateAccumulator(cal, config=cfg)
        hot = [
            NozzleReading("h1", "b", "Z01", 1, 1000, 1450.0, 1.0, 18.0),
            NozzleReading("h2", "b", "Z02", 1, 1001, 1460.0, 0.9, 18.0),
        ]
        acc.accumulate_zones(BushingTreeFolder(1).fold_readings(hot), cal)
        step = acc.apply_step()
        self.assertTrue(step.was_clipped)
        self.assertGreater(step.raw_l2_norm, 0.5)
        self.assertAlmostEqual(step.clipped_l2_norm, 0.5, places=12)

    def test_version_switch_isolates_stale_micro_gradients(self) -> None:
        cal_v1 = _cal(1, target_temp=1380.0)
        cal_v2 = _cal(2, target_temp=1388.0)
        acc = DrawRateAccumulator(cal_v1)
        folder = BushingTreeFolder(1)

        acc.accumulate_zones(folder.fold_readings(_frames()[:2]), cal_v1)
        self.assertEqual(acc.snapshot().pending_micro_batches, 1)

        discarded = acc.switch_calibration(cal_v2)
        self.assertEqual(discarded, 1)
        self.assertEqual(acc.isolated_stale_updates, 1)
        self.assertEqual(acc.snapshot().pending_micro_batches, 0)
        self.assertEqual(acc.preview_mean_gradients(), {})

    def test_accumulate_auto_isolates_when_calibration_version_changes(self) -> None:
        cal_v1 = _cal(1)
        cal_v2 = _cal(2, target_temp=1385.0)
        acc = DrawRateAccumulator(cal_v1)
        folder = BushingTreeFolder(1)

        acc.accumulate_zones(folder.fold_readings(_frames()[:2]), cal_v1)
        acc.accumulate_zones(folder.fold_readings(_frames()[2:4]), cal_v2)
        self.assertEqual(acc.calibration_version, 2)
        self.assertEqual(acc.isolated_stale_updates, 1)
        self.assertEqual(list(acc.snapshot().pending_sample_counts.keys()), ["Z02"])

    def test_quarantined_zones_excluded_from_gradient_updates(self) -> None:
        cal = _cal(1)
        acc = DrawRateAccumulator(cal)
        folded = BushingTreeFolder(1).fold_readings(_frames())
        acc.accumulate_zones(folded, cal, quarantined_zones={"Z02"})
        step = acc.apply_step()
        self.assertIn("Z01", step.zone_gradients)
        self.assertNotIn("Z02", step.zone_gradients)

    def test_deterministic_decay_schedule_depends_only_on_step_index(self) -> None:
        cal = _cal(1, gain=0.1)
        cfg = DrawAccumConfig(decay_rate=0.5, min_decay_factor=0.2)
        acc = DrawRateAccumulator(cal, config=cfg)
        self.assertAlmostEqual(acc.effective_gain(0), 0.1, places=12)
        self.assertAlmostEqual(acc.effective_gain(1), 0.05, places=12)
        self.assertAlmostEqual(acc.effective_gain(5), 0.02, places=12)

    def test_speed_bounds_clamped_and_snapshot_serializable(self) -> None:
        cal = _cal(1, gain=50.0)
        cfg = DrawAccumConfig(base_draw_speed_mps=18.0, min_draw_speed_mps=10.0, max_draw_speed_mps=25.0)
        acc = DrawRateAccumulator(cal, config=cfg)
        acc.accumulate_zones(BushingTreeFolder(1).fold_readings(_frames()), cal)
        step = acc.apply_step()
        self.assertLessEqual(step.zone_draw_speeds_mps["Z01"], 25.0)
        self.assertGreaterEqual(step.zone_draw_speeds_mps["Z02"], 10.0)
        self.assertEqual(step.to_dict()["step_index"], 1)
        self.assertEqual(acc.snapshot().to_dict()["step_index"], 1)


if __name__ == "__main__":
    unittest.main()
