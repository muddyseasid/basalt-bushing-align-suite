"""Six-regime parity auditor, fault replay suite, and bounded-memory benchmark."""

from __future__ import annotations

import random
import time
import tracemalloc
from typing import Sequence

from basalt_bushing_align.bushing_tree_fold import BushingTreeFolder, FoldSnapshot
from basalt_bushing_align.draw_rate_accum import DrawRateAccumulator
from basalt_bushing_align.filament_drift_fence import FilamentDriftFence
from basalt_bushing_align.furnace_snap_store import (
    CalibrationProfile,
    FurnaceSnapStore,
    VersionConflictError,
)
from basalt_bushing_align.melt_offset_norm import MeltOffsetNormalizer
from basalt_bushing_align.nozzle_frame_ingest import (
    NozzleFrameIngestor,
    NozzleReading,
    WatermarkPolicy,
)

from .schemas import (
    BenchmarkReport,
    FaultReplayReport,
    ParityAuditReport,
    RegimeDelta,
)

DEFAULT_ZONES: tuple[str, ...] = ("Z01", "Z02", "Z03", "Z04")


def generate_bushing_frames(
    item_count: int = 120,
    seed: int = 42,
    base_ts_ms: int = 1_700_000_000_000,
    batch_key: str = "demo-batch-001",
    calibration_version: int = 1,
    include_outliers: bool = False,
    include_padding: bool = True,
    include_future: bool = False,
) -> list[NozzleReading]:
    """Generate realistic alkali-resistant basalt bushing thermocouple & draw-tension frames."""
    rng = random.Random(seed)
    frames: list[NozzleReading] = []
    zone_offsets = {"Z01": -1.4, "Z02": 0.6, "Z03": 1.9, "Z04": -0.8}

    for idx in range(item_count):
        zone = DEFAULT_ZONES[idx % len(DEFAULT_ZONES)]
        tip_idx = (idx // len(DEFAULT_ZONES)) * 3 + 1
        temp = 1380.0 + zone_offsets[zone] + rng.uniform(-1.8, 1.8)
        tension = 2.40 + rng.uniform(-0.18, 0.18)
        speed = 18.2 + rng.uniform(-0.4, 0.4)

        if include_outliers and zone == "Z04":
            temp += 11.5
            tension = 0.72

        frames.append(
            NozzleReading(
                frame_id=f"F-{seed}-{idx:05d}",
                batch_key=batch_key,
                bushing_zone=zone,
                tip_index=tip_idx,
                event_ts_ms=base_ts_ms + idx * 10,
                melt_temp_c=temp,
                draw_tension_n=tension,
                draw_speed_mps=speed,
                is_plugged=False,
                is_padding=False,
                calibration_version=calibration_version,
            )
        )

    if include_padding:
        for pad_idx in range(max(2, item_count // 12)):
            zone = DEFAULT_ZONES[pad_idx % len(DEFAULT_ZONES)]
            frames.append(
                NozzleReading(
                    frame_id=f"PAD-{seed}-{pad_idx:04d}",
                    batch_key=batch_key,
                    bushing_zone=zone,
                    tip_index=9000 + pad_idx,
                    event_ts_ms=base_ts_ms + pad_idx * 5,
                    melt_temp_c=0.0 if pad_idx % 2 == 0 else 1999.0,
                    draw_tension_n=0.0,
                    draw_speed_mps=0.0,
                    is_plugged=(pad_idx % 2 == 1),
                    is_padding=(pad_idx % 2 == 0),
                    calibration_version=calibration_version,
                )
            )

    if include_future:
        watermark_bound = base_ts_ms + item_count * 10
        for f_idx in range(3):
            frames.append(
                NozzleReading(
                    frame_id=f"FUT-{seed}-{f_idx:03d}",
                    batch_key=batch_key,
                    bushing_zone="Z01",
                    tip_index=7000 + f_idx,
                    event_ts_ms=watermark_bound + 5_000 + f_idx * 100,
                    melt_temp_c=1450.0,
                    draw_tension_n=0.50,
                    draw_speed_mps=25.0,
                    calibration_version=calibration_version,
                )
            )

    return frames


def _run_regime(
    chunks: Sequence[Sequence[NozzleReading]],
    calibration: CalibrationProfile,
    watermark_ts_ms: int,
) -> tuple[FoldSnapshot, dict[str, float], dict[str, float]]:
    """Run ingest -> tree-fold -> drift-fence -> draw-accum over arbitrary chunk partitioning."""
    ingestor = NozzleFrameIngestor()
    folder = BushingTreeFolder(calibration_version=calibration.version)
    accum = DrawRateAccumulator(calibration=calibration)
    fence = FilamentDriftFence()
    policy = WatermarkPolicy(watermark_ts_ms=watermark_ts_ms)

    for idx, chunk in enumerate(chunks):
        ingested = ingestor.ingest(
            chunk,
            batch_key=f"regime-chunk-{idx}",
            policy=policy,
            calibration_version=calibration.version,
        )
        shard_states = folder.fold_readings(ingested.active_readings, calibration.version)
        folder.merge_into_state(shard_states)
        accum.accumulate_zones(shard_states, calibration)

    snap = folder.snapshot()
    step = accum.apply_step()
    report = fence.evaluate(snap.zones, calibration)
    return snap, step.zone_gradients, report.zone_weights


def _compare_regimes(
    regime: str,
    base_snap: FoldSnapshot,
    base_grads: dict[str, float],
    base_weights: dict[str, float],
    cand_snap: FoldSnapshot,
    cand_grads: dict[str, float],
    cand_weights: dict[str, float],
    tolerance: float,
) -> RegimeDelta:
    max_mean = 0.0
    max_var = 0.0
    max_grad = 0.0
    max_weight = 0.0

    for zone in sorted(base_snap.zones):
        b_st = base_snap.zones[zone]
        c_st = cand_snap.zones[zone]
        max_mean = max(max_mean, abs(b_st.mean_temp_c - c_st.mean_temp_c))
        max_var = max(max_var, abs(b_st.var_temp_c2 - c_st.var_temp_c2))
        max_grad = max(max_grad, abs(base_grads.get(zone, 0.0) - cand_grads.get(zone, 0.0)))
        max_weight = max(max_weight, abs(base_weights.get(zone, 0.0) - cand_weights.get(zone, 0.0)))

    passed = max(max_mean, max_var, max_grad, max_weight) <= tolerance
    return RegimeDelta(
        regime=regime,
        max_temp_mean_delta=max_mean,
        max_temp_var_delta=max_var,
        max_grad_delta=max_grad,
        max_weight_delta=max_weight,
        passed=passed,
    )


def _draw_zone_gradients(
    chunks: Sequence[Sequence[NozzleReading]],
    calibration: CalibrationProfile,
    watermark_ts_ms: int,
) -> dict[str, float]:
    """Per-zone mean draw gradients produced by an arbitrary chunk partition of one round."""
    ingestor = NozzleFrameIngestor()
    folder = BushingTreeFolder(calibration_version=calibration.version)
    policy = WatermarkPolicy(watermark_ts_ms=watermark_ts_ms)
    for idx, chunk in enumerate(chunks):
        ingested = ingestor.ingest(
            chunk, batch_key=f"zone-chunk-{idx}", policy=policy,
            calibration_version=calibration.version,
        )
        folder.merge_into_state(folder.fold_readings(ingested.active_readings, calibration.version))
    accum = DrawRateAccumulator(calibration=calibration)
    accum.accumulate_zones(folder.snapshot().zones, calibration)
    return accum.preview_mean_gradients()


class BushingAuditReplayer:
    """Executes six-regime parity checks and transactional fault-injection replays."""

    def verify_batch_parity(
        self,
        readings: Sequence[NozzleReading],
        calibration: CalibrationProfile,
        watermark_ts_ms: int,
        tolerance: float = 1e-12,
        seed: int = 77,
    ) -> ParityAuditReport:
        """Compare single, micro, shuffled, sharded, and padded execution against full batch."""
        base_snap, base_grads, base_weights = _run_regime(
            [readings], calibration, watermark_ts_ms
        )

        single_chunks = [[item] for item in readings]
        micro_size = 5
        micro_chunks = [readings[i : i + micro_size] for i in range(0, len(readings), micro_size)]

        rng = random.Random(seed)
        shuffled = list(readings)
        rng.shuffle(shuffled)

        shard_count = 3
        shards: list[list[NozzleReading]] = [[] for _ in range(shard_count)]
        for idx, item in enumerate(shuffled):
            shards[idx % shard_count].append(item)

        extra_pads = [
            NozzleReading(
                frame_id=f"EXTRA-PAD-{k}",
                batch_key="padded-regime",
                bushing_zone=DEFAULT_ZONES[k % len(DEFAULT_ZONES)],
                tip_index=9900 + k,
                event_ts_ms=watermark_ts_ms - 10,
                melt_temp_c=1950.0,
                draw_tension_n=0.0,
                draw_speed_mps=0.0,
                is_plugged=(k % 2 == 0),
                is_padding=(k % 2 == 1),
                calibration_version=calibration.version,
            )
            for k in range(12)
        ]
        padded_list = list(shuffled) + extra_pads
        rng.shuffle(padded_list)

        regime_inputs: list[tuple[str, Sequence[Sequence[NozzleReading]]]] = [
            ("single", single_chunks),
            ("micro_5", micro_chunks),
            ("shuffled", [shuffled]),
            ("sharded_3", shards),
            ("padded", [padded_list]),
        ]

        deltas: list[RegimeDelta] = []
        overall_max = 0.0
        for name, chunks in regime_inputs:
            snap, grads, weights = _run_regime(chunks, calibration, watermark_ts_ms)
            delta = _compare_regimes(
                name, base_snap, base_grads, base_weights, snap, grads, weights, tolerance
            )
            deltas.append(delta)
            overall_max = max(
                overall_max,
                delta.max_temp_mean_delta,
                delta.max_temp_var_delta,
                delta.max_grad_delta,
                delta.max_weight_delta,
            )

        zone_delta = self.compare_zone_partitioned_draw(readings, calibration, watermark_ts_ms)
        overall_max = max(
            overall_max,
            zone_delta.max_temp_mean_delta,
            zone_delta.max_temp_var_delta,
            zone_delta.max_grad_delta,
            zone_delta.max_weight_delta,
        )

        return ParityAuditReport(
            calibration_version=calibration.version,
            tolerance=tolerance,
            active_frame_count=base_snap.total_active_count,
            overall_max_delta=overall_max,
            all_passed=all(d.passed for d in deltas) and zone_delta.passed,
            regimes=tuple(deltas),
            zone_partition_delta=zone_delta,
        )

    def compare_zone_partitioned_draw(
        self,
        readings: Sequence[NozzleReading],
        calibration: CalibrationProfile,
        watermark_ts_ms: int,
        tolerance: float = 1e-12,
    ) -> RegimeDelta:
        """Compare whole-batch per-zone draw speeds against zone-partitioned reporting.

        Each zone arrives as its own submission (sharded reporting); the resulting per-zone
        speeds must match the single whole-batch submission exactly.
        """
        by_zone: dict[str, list[NozzleReading]] = {}
        for item in readings:
            by_zone.setdefault(item.bushing_zone, []).append(item)

        whole_grads = _draw_zone_gradients([readings], calibration, watermark_ts_ms)
        zone_grads = _draw_zone_gradients(
            [by_zone[zone] for zone in sorted(by_zone, reverse=True)],
            calibration,
            watermark_ts_ms,
        )
        zones = sorted(set(whole_grads) | set(zone_grads))
        max_grad = max(
            (abs(whole_grads.get(z, 0.0) - zone_grads.get(z, 0.0)) for z in zones),
            default=0.0,
        )
        passed = max_grad <= tolerance
        return RegimeDelta(
            regime="zone_partitioned",
            max_temp_mean_delta=0.0,
            max_temp_var_delta=0.0,
            max_grad_delta=max_grad,
            max_weight_delta=0.0,
            passed=passed,
        )

    def verify_fault_replay(self, seed: int = 42, tolerance: float = 1e-12) -> FaultReplayReport:
        """Verify late retraction accuracy, idempotency, optimistic lock, and rollback isolation."""
        store = FurnaceSnapStore(":memory:")
        try:
            cal_v1 = store.get_active_calibration()
            frames = generate_bushing_frames(
                item_count=80,
                seed=seed,
                include_padding=False,
                calibration_version=cal_v1.version,
            )
            part_a = frames[:52]
            part_b = frames[52:]
            wm = max(f.event_ts_ms for f in frames) + 1_000

            # 1. Late-shard retraction accuracy: fold(A) + fold(B) - retract(B) == fold(A)
            ingestor = NozzleFrameIngestor()
            policy = WatermarkPolicy(watermark_ts_ms=wm)
            batch_a = ingestor.ingest(part_a, "fault-a", policy, cal_v1.version)
            batch_b = ingestor.ingest(part_b, "fault-b", policy, cal_v1.version)

            folder_only_a = BushingTreeFolder(cal_v1.version)
            snap_only_a = folder_only_a.fold_and_merge_batch(batch_a)

            folder_ab = BushingTreeFolder(cal_v1.version)
            folder_ab.fold_and_merge_batch(batch_a)
            folder_ab.fold_and_merge_batch(batch_b)
            snap_retracted = folder_ab.retract_readings(batch_b.active_readings)

            retract_delta = 0.0
            for zone, st_a in snap_only_a.zones.items():
                st_r = snap_retracted.zones[zone]
                retract_delta = max(
                    retract_delta,
                    abs(st_a.mean_temp_c - st_r.mean_temp_c),
                    abs(st_a.var_temp_c2 - st_r.var_temp_c2),
                )
            retraction_passed = retract_delta <= tolerance

            # 2. Idempotent commit deduplication
            res1 = store.commit_batch(
                batch_key="replay-idem-1",
                calibration_version=cal_v1.version,
                watermark_ts_ms=wm,
                active_count=batch_a.stats.active_count,
                masked_count=batch_a.stats.masked_count,
                digest=batch_a.canonical_digest,
                payload=snap_only_a.to_dict(),
            )
            res2 = store.commit_batch(
                batch_key="replay-idem-1",
                calibration_version=cal_v1.version,
                watermark_ts_ms=wm,
                active_count=batch_a.stats.active_count,
                masked_count=batch_a.stats.masked_count,
                digest=batch_a.canonical_digest,
                payload=snap_only_a.to_dict(),
            )
            idempotent_passed = (not res1.idempotent_replay) and res2.idempotent_replay

            # 3. Optimistic locking rejects stale expected_rev
            store.register_or_update_calibration(cal_v1, expected_rev=1)
            optimistic_passed = False
            try:
                store.register_or_update_calibration(cal_v1, expected_rev=1)
            except VersionConflictError:
                optimistic_passed = True

            # 4. Version switch / rollback isolates stale micro-batch gradients
            accum = DrawRateAccumulator(cal_v1)
            accum.accumulate_zones(snap_only_a.zones, cal_v1)
            cal_v2, _ = store.activate_version(2, reason="fault_replay_switch")
            discarded = accum.switch_calibration(cal_v2)
            rollback_passed = (
                discarded == 1
                and accum.snapshot().pending_micro_batches == 0
                and accum.calibration_version == 2
            )

            all_ok = (
                retraction_passed
                and idempotent_passed
                and optimistic_passed
                and rollback_passed
            )
            return FaultReplayReport(
                retraction_max_delta=retract_delta,
                retraction_passed=retraction_passed,
                idempotent_replay_passed=idempotent_passed,
                optimistic_lock_passed=optimistic_passed,
                rollback_isolation_passed=rollback_passed,
                isolated_stale_updates=accum.isolated_stale_updates,
                all_passed=all_ok,
            )
        finally:
            store.close()


def run_memory_benchmark(
    items: int = 600,
    batches: int = 12,
    seed: int = 42,
) -> BenchmarkReport:
    """Measure streaming throughput, P95 batch latency, and tracemalloc peak memory."""
    safe_batches = max(1, batches)
    per_batch = max(4, items // safe_batches)
    total_items = per_batch * safe_batches

    ingestor = NozzleFrameIngestor()
    normalizer = MeltOffsetNormalizer()
    folder = BushingTreeFolder(calibration_version=1)
    cal = CalibrationProfile(
        version=1,
        target_temp_c=1380.0,
        target_tension_n=2.40,
        step_gain=0.05,
        drift_alarm_c=6.5,
        min_tension_n=1.10,
    )
    accum = DrawRateAccumulator(cal)
    fence = FilamentDriftFence()

    latencies_ms: list[float] = []
    tracemalloc.start()
    t_start = time.perf_counter()
    try:
        for b_idx in range(safe_batches):
            base_ts = 1_700_000_000_000 + b_idx * 10_000
            frames = generate_bushing_frames(
                item_count=per_batch,
                seed=seed + b_idx,
                base_ts_ms=base_ts,
                batch_key=f"bench-{b_idx:04d}",
                include_padding=True,
            )
            wm = base_ts + per_batch * 10 + 100
            bt0 = time.perf_counter()
            ingested = ingestor.ingest(frames, f"bench-{b_idx:04d}", WatermarkPolicy(wm), 1)
            norm_profiles = normalizer.normalize_batch(ingested)
            snap = folder.fold_and_merge_batch(ingested)
            report = fence.evaluate(snap.zones, cal, norm_profiles)
            accum.accumulate_zones(snap.zones, cal, set(report.quarantined_zones))
            accum.apply_step()
            latencies_ms.append((time.perf_counter() - bt0) * 1000.0)
        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    ordered_lat = sorted(latencies_ms)
    p95_idx = min(len(ordered_lat) - 1, int(0.95 * len(ordered_lat)))
    p95_ms = ordered_lat[p95_idx]
    throughput = total_items / max(1e-6, elapsed_ms / 1000.0)
    zone_count = len(folder.snapshot().zones)

    return BenchmarkReport(
        total_items=total_items,
        batch_count=safe_batches,
        elapsed_ms=elapsed_ms,
        throughput_items_per_sec=throughput,
        p95_batch_latency_ms=p95_ms,
        peak_memory_bytes=peak_bytes,
        zone_state_count=zone_count,
        memory_per_item_bytes=peak_bytes / max(1, total_items),
    )
