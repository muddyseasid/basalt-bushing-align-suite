"""Dedicated unit tests for filament_drift_fence."""

from __future__ import annotations

import math
import unittest

from basalt_bushing_align.bushing_tree_fold import BushingTreeFolder
from basalt_bushing_align.filament_drift_fence import (
    DriftPolicy,
    FilamentDriftFence,
    stable_softmax_weights,
)
from basalt_bushing_align.furnace_snap_store import CalibrationProfile
from basalt_bushing_align.nozzle_frame_ingest import NozzleReading


def _cal(version: int = 1, drift_alarm_c: float = 6.5, min_tension_n: float = 1.1) -> CalibrationProfile:
    return CalibrationProfile(
        version=version,
        target_temp_c=1380.0,
        target_tension_n=2.40,
        step_gain=0.05,
        drift_alarm_c=drift_alarm_c,
        min_tension_n=min_tension_n,
    )


class TestFilamentDriftFence(unittest.TestCase):
    """Covers overflow/underflow-safe shifted-max weights, outlier quarantine, and shock alerts."""

    def test_extreme_magnitude_weights_no_overflow_or_nan(self) -> None:
        high = stable_softmax_weights({"Z01": 1000.0, "Z02": 1001.0, "Z03": 999.0})
        self.assertAlmostEqual(sum(high.values()), 1.0, places=12)
        self.assertTrue(all(math.isfinite(w) and w >= 0.0 for w in high.values()))
        self.assertGreater(high["Z02"], high["Z01"])

        low = stable_softmax_weights({"Z01": -1000.0, "Z02": -1002.0, "Z03": -1001.0})
        self.assertAlmostEqual(sum(low.values()), 1.0, places=12)
        self.assertTrue(all(math.isfinite(w) and w >= 0.0 for w in low.values()))

        huge_gap = stable_softmax_weights({"Z01": 1000.0, "Z02": -1000.0})
        self.assertAlmostEqual(huge_gap["Z01"], 1.0, places=12)
        self.assertEqual(huge_gap["Z02"], 0.0)

    def test_empty_and_invalid_softmax_inputs(self) -> None:
        self.assertEqual(stable_softmax_weights({}), {})
        with self.assertRaises(ValueError):
            stable_softmax_weights({"Z01": 1.0}, tau=0.0)
        with self.assertRaises(ValueError):
            stable_softmax_weights({"Z01": math.nan}, tau=1.0)

    def test_thermal_drift_and_tension_drop_quarantine_zone(self) -> None:
        cal = _cal(1, drift_alarm_c=5.0, min_tension_n=1.2)
        readings = [
            NozzleReading("n1", "b", "Z01", 1, 1000, 1381.0, 2.35, 18.0),
            NozzleReading("n2", "b", "Z02", 1, 1001, 1392.0, 0.70, 18.0),
        ]
        folded = BushingTreeFolder(1).fold_readings(readings)
        report = FilamentDriftFence().evaluate(folded, cal)
        self.assertEqual(report.healthy_zones, ("Z01",))
        self.assertEqual(report.quarantined_zones, ("Z02",))
        self.assertEqual(len(report.alerts), 1)
        self.assertIn("thermal_drift_exceeded", report.alerts[0].reason)
        self.assertIn("filament_tension_drop", report.alerts[0].reason)

    def test_spread_spike_triggers_quarantine_alert(self) -> None:
        cal = _cal(1, drift_alarm_c=20.0, min_tension_n=0.5)
        readings = [
            NozzleReading("s1", "b", "Z03", 1, 1000, 1370.0, 2.4, 18.0),
            NozzleReading("s2", "b", "Z03", 2, 1001, 1390.0, 2.4, 18.0),
        ]
        folded = BushingTreeFolder(1).fold_readings(readings)
        fence = FilamentDriftFence(DriftPolicy(spread_alarm_std_c=4.0))
        report = fence.evaluate(folded, cal)
        self.assertEqual(report.quarantined_zones, ("Z03",))
        self.assertIn("thermal_spread_spike", report.alerts[0].reason)

    def test_calibration_version_tighter_threshold_changes_quarantine(self) -> None:
        readings = [
            NozzleReading("v1", "b", "Z01", 1, 1000, 1385.5, 2.30, 18.0),
        ]
        folded = BushingTreeFolder(1).fold_readings(readings)
        fence = FilamentDriftFence()
        rep_loose = fence.evaluate(folded, _cal(1, drift_alarm_c=6.5))
        rep_tight = fence.evaluate(folded, _cal(2, drift_alarm_c=4.0))
        self.assertEqual(rep_loose.quarantined_zones, ())
        self.assertEqual(rep_tight.quarantined_zones, ("Z01",))
        self.assertEqual(rep_tight.calibration_version, 2)

    def test_detect_single_frame_shocks_ignores_masked_frames(self) -> None:
        cal = _cal(1, min_tension_n=1.2)
        readings = [
            NozzleReading("ok-1", "b", "Z01", 1, 1000, 1380.0, 2.30, 18.0),
            NozzleReading("shock-1", "b", "Z02", 2, 1001, 1380.0, 0.40, 18.0),
            NozzleReading("pad-0", "b", "Z02", 3, 1002, 0.0, 0.0, 0.0, is_padding=True),
        ]
        shocks = FilamentDriftFence().detect_single_frame_shocks(readings, cal)
        self.assertEqual(shocks, ["shock-1"])

    def test_report_serialization_is_deterministic(self) -> None:
        cal = _cal(1)
        readings = [
            NozzleReading("d1", "b", "Z02", 1, 1000, 1381.0, 2.40, 18.0),
            NozzleReading("d2", "b", "Z01", 1, 1001, 1380.5, 2.38, 18.0),
        ]
        folded = BushingTreeFolder(1).fold_readings(readings)
        payload = FilamentDriftFence().evaluate(folded, cal).to_dict()
        self.assertEqual(list(payload["zone_weights"].keys()), ["Z01", "Z02"])
        self.assertAlmostEqual(sum(payload["zone_weights"].values()), 1.0, places=12)


if __name__ == "__main__":
    unittest.main()
