"""Dedicated unit tests for melt_offset_norm."""

from __future__ import annotations

import math
import random
import unittest

from basalt_bushing_align.melt_offset_norm import (
    MeltOffsetNormalizer,
    NormConfig,
    compute_shifted_moments,
)
from basalt_bushing_align.nozzle_frame_ingest import (
    NozzleFrameIngestor,
    NozzleReading,
    WatermarkPolicy,
)


def _temp_reading(fid: str, temp: float, zone: str = "Z01", tip: int = 1) -> NozzleReading:
    return NozzleReading(
        frame_id=fid,
        batch_key="b-norm",
        bushing_zone=zone,
        tip_index=tip,
        event_ts_ms=1_000 + tip,
        melt_temp_c=temp,
        draw_tension_n=2.4,
        draw_speed_mps=18.0,
    )


class TestMeltOffsetNorm(unittest.TestCase):
    """Covers large-offset cancellation protection, zero-variance/empty guards, and calibration."""

    def test_large_offset_variance_avoids_cancellation(self) -> None:
        offset = 1e8
        values = [offset + 1.0, offset + 2.0, offset + 3.0, offset + 4.0]
        anchor, mean_val, var_val, std_val, is_deg = compute_shifted_moments(values)
        self.assertFalse(is_deg)
        self.assertAlmostEqual(mean_val, offset + 2.5, places=6)
        self.assertAlmostEqual(var_val, 1.25, places=12)
        self.assertAlmostEqual(std_val, math.sqrt(1.25), places=12)
        self.assertGreaterEqual(anchor, offset)

    def test_zero_variance_and_empty_bucket_guard(self) -> None:
        normalizer = MeltOffsetNormalizer()
        empty_profile = normalizer.normalize_zone("Z01", [])
        self.assertTrue(empty_profile.is_empty)
        self.assertTrue(empty_profile.is_degenerate)
        self.assertEqual(empty_profile.variance_c2, 0.0)
        self.assertEqual(empty_profile.std_c, 0.0)

        constant_readings = [_temp_reading(f"c-{i}", 1380.0, tip=i) for i in range(6)]
        const_profile = normalizer.normalize_zone("Z01", constant_readings)
        self.assertFalse(const_profile.is_empty)
        self.assertTrue(const_profile.is_degenerate)
        self.assertEqual(const_profile.variance_c2, 0.0)
        self.assertTrue(all(item.zscore == 0.0 for item in const_profile.normalized))

    def test_single_item_bucket_is_safe_and_finite(self) -> None:
        normalizer = MeltOffsetNormalizer()
        prof = normalizer.normalize_zone("Z02", [_temp_reading("solo", 1384.2, zone="Z02")])
        self.assertEqual(prof.count, 1)
        self.assertTrue(prof.is_degenerate)
        self.assertAlmostEqual(prof.mean_c, 1384.2, places=12)
        self.assertEqual(prof.normalized[0].zscore, 0.0)

    def test_permutation_invariance_under_large_baseline(self) -> None:
        rng = random.Random(123)
        base = [1e8 + 0.123456789 * k for k in range(30)]
        shuffled = list(base)
        rng.shuffle(shuffled)
        m1 = compute_shifted_moments(base)
        m2 = compute_shifted_moments(shuffled)
        self.assertEqual(m1[1], m2[1])
        self.assertEqual(m1[2], m2[2])

    def test_sample_variance_flag_matches_unbiased_denominator(self) -> None:
        values = [1378.0, 1380.0, 1382.0, 1384.0]
        _, _, pop_var, _, _ = compute_shifted_moments(values, use_sample_variance=False)
        _, _, smp_var, _, _ = compute_shifted_moments(values, use_sample_variance=True)
        self.assertAlmostEqual(pop_var, 5.0, places=12)
        self.assertAlmostEqual(smp_var, 20.0 / 3.0, places=12)

    def test_zscore_clipping_and_calibration_version_propagation(self) -> None:
        normalizer = MeltOffsetNormalizer(NormConfig(zscore_clip=3.0))
        bound = normalizer.with_calibration(calibration_version=2, reference_temp_c=1386.0)
        readings = [_temp_reading(f"r-{i}", 1380.0, tip=i) for i in range(25)]
        readings.append(_temp_reading("r-spike", 1450.0, tip=99))
        prof = bound.normalize_zone("Z01", readings)
        self.assertEqual(prof.calibration_version, 2)
        spike_z = [item.zscore for item in prof.normalized if item.frame_id == "r-spike"][0]
        self.assertLessEqual(spike_z, 3.0)
        self.assertAlmostEqual(prof.offset_from_target_c, prof.mean_c - 1386.0, places=12)

    def test_normalize_batch_ignores_masked_readings_and_serializes(self) -> None:
        ingestor = NozzleFrameIngestor()
        readings = [
            _temp_reading("a1", 1379.0, zone="Z01", tip=1),
            _temp_reading("a2", 1381.0, zone="Z01", tip=2),
            _temp_reading("b1", 1383.0, zone="Z02", tip=1),
            NozzleReading("pad", "b", "Z01", 9, 1005, 0.0, 0.0, 0.0, is_padding=True),
        ]
        batch = ingestor.ingest(readings, "b-n", WatermarkPolicy(watermark_ts_ms=5_000), 1)
        profiles = MeltOffsetNormalizer().normalize_batch(batch)
        self.assertEqual(sorted(profiles.keys()), ["Z01", "Z02"])
        self.assertAlmostEqual(profiles["Z01"].mean_c, 1380.0, places=12)
        summary = profiles["Z01"].to_summary_dict()
        self.assertEqual(summary["count"], 2)


if __name__ == "__main__":
    unittest.main()
