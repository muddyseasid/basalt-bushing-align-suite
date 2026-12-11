"""Dedicated unit tests for bushing_tree_fold."""

from __future__ import annotations

import random
import unittest

from basalt_bushing_align.bushing_tree_fold import (
    BushingTreeFolder,
    dd_add,
    dd_div,
    dd_from_float,
    dd_mul,
    dd_sub,
    merge_zone_states,
    retract_zone_state,
)
from basalt_bushing_align.melt_offset_norm import MeltOffsetNormalizer
from basalt_bushing_align.nozzle_frame_ingest import (
    NozzleFrameIngestor,
    NozzleReading,
    WatermarkPolicy,
)


def _sample_readings(count: int = 48, seed: int = 17) -> list[NozzleReading]:
    rng = random.Random(seed)
    zones = ("Z01", "Z02", "Z03")
    items: list[NozzleReading] = []
    for i in range(count):
        z = zones[i % len(zones)]
        items.append(
            NozzleReading(
                frame_id=f"T-{i:04d}",
                batch_key="fold-batch",
                bushing_zone=z,
                tip_index=i,
                event_ts_ms=10_000 + i * 5,
                melt_temp_c=1380.0 + rng.uniform(-3.5, 3.5),
                draw_tension_n=2.4 + rng.uniform(-0.25, 0.25),
                draw_speed_mps=18.0 + rng.uniform(-0.5, 0.5),
            )
        )
    return items


class TestBushingTreeFold(unittest.TestCase):
    """Covers double-double tree folding, 5-mode batch parity, padding isolation, and retraction."""

    def test_double_double_arithmetic_preserves_low_order_bits(self) -> None:
        big = dd_from_float(1e9)
        small = dd_from_float(1e-7)
        res = dd_sub(dd_add(big, small), big)
        self.assertAlmostEqual(res.to_float(), 1e-7, places=15)
        prod = dd_mul(dd_from_float(3.0), dd_div(dd_from_float(1.0), dd_from_float(3.0)))
        self.assertAlmostEqual(prod.to_float(), 1.0, places=15)

    def test_single_micro_full_shuffle_shard_parity(self) -> None:
        readings = _sample_readings(count=60, seed=99)

        # Full batch
        full_folder = BushingTreeFolder(1)
        full_folder.merge_into_state(full_folder.fold_readings(readings))
        full_snap = full_folder.snapshot()

        # Single-record streaming
        single_folder = BushingTreeFolder(1)
        for item in readings:
            single_folder.merge_into_state(single_folder.fold_readings([item]))
        single_snap = single_folder.snapshot()

        # Micro-batch of 7
        micro_folder = BushingTreeFolder(1)
        for i in range(0, len(readings), 7):
            micro_folder.merge_into_state(micro_folder.fold_readings(readings[i : i + 7]))
        micro_snap = micro_folder.snapshot()

        # Shuffled
        rng = random.Random(314)
        shuffled = list(readings)
        rng.shuffle(shuffled)
        shuf_folder = BushingTreeFolder(1)
        shuf_folder.merge_into_state(shuf_folder.fold_readings(shuffled))
        shuf_snap = shuf_folder.snapshot()

        # 4-shard partition
        shard_folder = BushingTreeFolder(1)
        shards = [shuffled[k::4] for k in range(4)]
        for sh in shards:
            shard_folder.merge_into_state(shard_folder.fold_readings(sh))
        shard_snap = shard_folder.snapshot()

        for cand in (single_snap, micro_snap, shuf_snap, shard_snap):
            self.assertEqual(cand.total_active_count, full_snap.total_active_count)
            for zone, base_st in full_snap.zones.items():
                st = cand.zones[zone]
                self.assertAlmostEqual(st.mean_temp_c, base_st.mean_temp_c, delta=1e-12)
                self.assertAlmostEqual(st.var_temp_c2, base_st.var_temp_c2, delta=1e-12)
                self.assertAlmostEqual(st.mean_tension_n, base_st.mean_tension_n, delta=1e-12)
                self.assertAlmostEqual(st.mean_speed_mps, base_st.mean_speed_mps, delta=1e-12)

    def test_padding_and_plugged_frames_zero_contribution(self) -> None:
        readings = _sample_readings(count=24, seed=5)
        padded = list(readings) + [
            NozzleReading("p1", "b", "Z01", 900, 10000, 0.0, 0.0, 0.0, is_padding=True),
            NozzleReading("p2", "b", "Z02", 901, 10001, 2500.0, 99.0, 80.0, is_plugged=True),
        ]
        f1 = BushingTreeFolder(1)
        f1.merge_into_state(f1.fold_readings(readings))
        f2 = BushingTreeFolder(1)
        f2.merge_into_state(f2.fold_readings(padded))
        self.assertEqual(f1.snapshot().fold_digest, f2.snapshot().fold_digest)

    def test_late_shard_retraction_matches_clean_fold(self) -> None:
        readings = _sample_readings(count=45, seed=21)
        part_a = readings[:30]
        part_b = readings[30:]

        clean = BushingTreeFolder(1)
        clean.merge_into_state(clean.fold_readings(part_a))
        snap_clean = clean.snapshot()

        combined = BushingTreeFolder(1)
        combined.merge_into_state(combined.fold_readings(part_a))
        combined.merge_into_state(combined.fold_readings(part_b))
        snap_retracted = combined.retract_readings(part_b)

        for zone, base_st in snap_clean.zones.items():
            st = snap_retracted.zones[zone]
            self.assertEqual(st.count, base_st.count)
            self.assertAlmostEqual(st.mean_temp_c, base_st.mean_temp_c, delta=1e-12)
            self.assertAlmostEqual(st.var_temp_c2, base_st.var_temp_c2, delta=1e-12)

    def test_retract_entire_zone_and_over_retract_error(self) -> None:
        readings = _sample_readings(count=6, seed=11)
        z01 = [r for r in readings if r.bushing_zone == "Z01"]
        folder = BushingTreeFolder(1)
        folder.merge_into_state(folder.fold_readings(z01))
        snap = folder.retract_readings(z01)
        self.assertNotIn("Z01", snap.zones)

        with self.assertRaises(ValueError):
            folder.retract_readings(z01)

    def test_zone_mismatch_raises_in_merge_and_retract(self) -> None:
        readings = _sample_readings(count=6, seed=8)
        folder = BushingTreeFolder(1)
        folded = folder.fold_readings(readings)
        with self.assertRaises(ValueError):
            merge_zone_states(folded["Z01"], folded["Z02"])
        with self.assertRaises(ValueError):
            retract_zone_state(folded["Z01"], folded["Z02"])

    def test_fold_matches_melt_offset_normalizer_and_resets_on_version(self) -> None:
        readings = _sample_readings(count=36, seed=33)
        ingestor = NozzleFrameIngestor()
        batch = ingestor.ingest(readings, "b-check", WatermarkPolicy(watermark_ts_ms=50_000), 1)
        norm_profiles = MeltOffsetNormalizer().normalize_batch(batch)
        folder = BushingTreeFolder(1)
        folder.fold_and_merge_batch(batch)
        self.assertLessEqual(folder.verify_against_norm(norm_profiles), 1e-12)

        folder.reset_for_version(2)
        self.assertEqual(folder.calibration_version, 2)
        self.assertEqual(folder.snapshot().total_active_count, 0)


if __name__ == "__main__":
    unittest.main()
