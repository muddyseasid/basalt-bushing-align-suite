"""Top-level orchestration workflow wiring all seven basalt bushing domain modules."""

from __future__ import annotations

import hashlib
import threading
import time
from pathlib import Path
from typing import Any, Iterable

from .bushing_audit_replay import (
    BushingAuditReplayer,
    generate_bushing_frames,
    run_memory_benchmark,
)
from .bushing_tree_fold import BushingTreeFolder
from .draw_rate_accum import DEFAULT_ROUND_KEY, DrawRateAccumulator, DrawWindowPolicy
from .filament_drift_fence import DriftFenceReport, FilamentDriftFence
from .furnace_snap_store import CalibrationProfile, FurnaceSnapStore
from .melt_offset_norm import MeltOffsetNormalizer
from .nozzle_frame_ingest import (
    NozzleFrameIngestor,
    NozzleReading,
    WatermarkPolicy,
)


def _sample_hash(round_id: str, reading: NozzleReading) -> str:
    """Stable hash of a physical sample within a sampling round.

    The batch/shard that delivered the reading is deliberately excluded, so a retry under a
    different ``batch_key`` hashes to the same sample and cannot be double-counted.
    """
    token = f"{round_id}|{reading.bushing_zone}|{reading.tip_index}|{reading.event_ts_ms}"
    return hashlib.sha256(token.encode("utf-8")).hexdigest()[:32]


class BushingAlignmentWorkflow:
    """Stateful workflow propagating active calibration versions across all 7 subpackages."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        window_policy: DrawWindowPolicy | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._store = FurnaceSnapStore(db_path=db_path)
        active = self._store.get_active_calibration()

        self._ingestor = NozzleFrameIngestor()
        self._normalizer = MeltOffsetNormalizer().with_calibration(
            calibration_version=active.version,
            reference_temp_c=active.target_temp_c,
        )
        self._folder = BushingTreeFolder(calibration_version=active.version)
        self._accumulator = DrawRateAccumulator(
            calibration=active,
            window_policy=window_policy,
        )
        self._fence = FilamentDriftFence()
        self._auditor = BushingAuditReplayer()

        self._last_drift_report: DriftFenceReport = DriftFenceReport(
            calibration_version=active.version
        )
        self._last_watermark_ts_ms: int = 0
        self._last_step_payload: dict[str, Any] | None = None
        self._last_draw_decisions: dict[str, Any] = {}
        # Per sampling round: earliest event timestamp and the zone roster seen so far.
        self._round_started_ts_ms: dict[str, int] = {}
        self._round_zone_order: dict[str, tuple[str, ...]] = {}
        self._restore_draw_state(active)
    def close(self) -> None:
        """Release underlying SQLite resources."""
        with self._lock:
            self._store.close()

    def active_calibration(self) -> CalibrationProfile:
        """Return currently active calibration profile from SQLite WAL store."""
        with self._lock:
            return self._store.get_active_calibration()

    def _restore_draw_state(self, calibration: CalibrationProfile) -> None:
        """Rehydrate once-per-zone draw state after a process restart."""
        step_index, speeds = self._store.load_draw_speed_state(calibration.version)
        self._accumulator.restore_state(step_index, speeds)
        self._accumulator.restore_round_bases(
            self._store.load_round_bases(calibration.version)
        )
        self._accumulator.restore_round_states(
            self._store.load_round_states(calibration.version)
        )
        for round_key, seq in self._store.list_round_sequences(calibration.version):
            self._accumulator.note_round_seq(round_key, seq)
        severities = self._store.load_round_severities(calibration.version)
        if severities:
            self._last_drift_report = DriftFenceReport(
                calibration_version=calibration.version,
                zone_severity_scores=severities,
                zone_weights={},
                healthy_zones=(),
                quarantined_zones=tuple(
                    self._store.load_round_quarantined(calibration.version)
                ),
            )

    def ingest_and_align(
        self,
        readings: Iterable[NozzleReading],
        batch_key: str,
        watermark_ts_ms: int,
        apply_draw_step: bool = True,
        zone: str | None = None,
        now_ts_ms: int | None = None,
        round_key: str | None = None,
        expected_zones: Iterable[str] | None = None,
    ) -> dict[str, Any]:
        """Run full causal ingest -> norm -> tree-fold -> drift-fence -> draw-accum -> commit.

        ``zone`` restricts this call to one bushing zone so that sharded/partitioned
        reporting feeds exactly the same per-zone statistics as a mixed batch.

        ``batch_key`` is the idempotency key for the commit. ``round_key`` identifies the
        sampling round whose readings are being assembled; it defaults to ``batch_key``.
        Shards of one round should share a ``round_key`` and a common ``expected_zones``
        so each zone's draw adjustment fires at most once and late neighbours can be waited
        for. ``now_ts_ms`` lets callers supply the scheduler clock for window decisions.
        """
        with self._lock:
            calibration = self._store.get_active_calibration()
            self._sync_calibration_downstream(calibration)

            policy = WatermarkPolicy(watermark_ts_ms=watermark_ts_ms)
            ingested = self._ingestor.ingest(
                readings=readings,
                batch_key=batch_key,
                policy=policy,
                calibration_version=calibration.version,
                zone=zone,
            )

            existing = self._store.get_commit(batch_key)
            if existing is not None:
                if existing.digest != ingested.canonical_digest:
                    return self._idempotency_replay_payload(
                        batch_key=batch_key,
                        calibration=calibration,
                        ingested=ingested,
                    )
                return {
                    "batch_key": batch_key,
                    "idempotent_replay": True,
                    "calibration_version": calibration.version,
                    "commit": existing.to_dict(),
                    "ingest": ingested.to_summary_dict(),
                    "fold_snapshot": self._folder.snapshot().to_dict(),
                    "drift_report": self._last_drift_report.to_dict(),
                    "draw_step": self._last_step_payload,
                    "draw_decisions": self._last_draw_decisions,
                }

            norm_profiles = self._normalizer.normalize_batch(ingested)
            round_id = round_key or DEFAULT_ROUND_KEY
            round_seq = self._store.round_sequence(calibration.version, round_id)
            self._accumulator.note_round_seq(round_id, round_seq)
            fresh_readings, cross_batch_duplicates = self._claim_round_samples(
                calibration.version, round_id, ingested.active_readings
            )
            shard_states = self._folder.fold_readings(
                fresh_readings,
                calibration_version=calibration.version,
            )

            shard_zones = tuple(sorted(
                z for z, st in shard_states.items() if st.count > 0
            ))
            self._round_zone_order[round_id] = tuple(
                sorted(set(self._round_zone_order.get(round_id, ())) | set(shard_zones))
            )
            if ingested.active_readings:
                round_start = min(r.event_ts_ms for r in ingested.active_readings)
                self._round_started_ts_ms[round_id] = min(
                    self._round_started_ts_ms.get(round_id, round_start), round_start
                )

            fold_snapshot = self._folder.merge_into_state(shard_states)
            drift_report = self._fence.evaluate(
                zone_states=fold_snapshot.zones,
                calibration=calibration,
                norm_profiles=norm_profiles,
            )
            self._last_drift_report = drift_report
            self._last_watermark_ts_ms = max(self._last_watermark_ts_ms, watermark_ts_ms)
            self._store.save_round_drift(
                calibration_version=calibration.version,
                round_key=round_id,
                zone_severity_scores=drift_report.zone_severity_scores,
                quarantined_zones=drift_report.quarantined_zones,
            )

            self._accumulator.accumulate_zones(
                zone_states=shard_states,
                calibration=calibration,
                quarantined_zones=set(drift_report.quarantined_zones),
                round_key=round_id,
            )

            step_payload: dict[str, Any] | None = None
            decisions: dict[str, Any] = {}
            if apply_draw_step:
                step_payload, decisions = self._apply_round_draw_steps(
                    round_id=round_id,
                    round_seq=round_seq,
                    shard_zones=shard_zones,
                    calibration=calibration,
                    expected_zones=expected_zones,
                    now_ts_ms=now_ts_ms,
                )
                self._last_step_payload = step_payload
                self._last_draw_decisions = decisions

            commit_payload = {
                "fold_digest": fold_snapshot.fold_digest,
                "quarantined_zones": list(drift_report.quarantined_zones),
                "step_index": self._accumulator.snapshot().step_index,
                "zone_order": list(shard_zones),
                "round_key": round_id,
                "cross_batch_duplicates": cross_batch_duplicates,
            }
            commit_res = self._store.commit_batch(
                batch_key=batch_key,
                calibration_version=calibration.version,
                watermark_ts_ms=watermark_ts_ms,
                active_count=ingested.stats.active_count,
                masked_count=ingested.stats.masked_count,
                digest=ingested.canonical_digest,
                payload=commit_payload,
            )
            norm_divergence = self._folder.verify_against_norm(norm_profiles)

            return {
                "batch_key": batch_key,
                "idempotent_replay": commit_res.idempotent_replay,
                "calibration_version": calibration.version,
                "norm_fold_max_delta": norm_divergence,
                "commit": commit_res.record.to_dict(),
                "ingest": ingested.to_summary_dict(),
                "fold_snapshot": fold_snapshot.to_dict(),
                "drift_report": drift_report.to_dict(),
                "draw_step": step_payload,
                "draw_decisions": decisions,
            }

    def _claim_round_samples(
        self,
        calibration_version: int,
        round_id: str,
        readings: Iterable[NozzleReading],
    ) -> tuple[list[NozzleReading], int]:
        """Keep only physical samples not yet claimed by this round (persisted across restarts)."""
        readings = list(readings)
        by_hash: dict[str, NozzleReading] = {}
        for item in readings:
            by_hash.setdefault(_sample_hash(round_id, item), item)
        claimed = self._store.claim_round_samples(
            calibration_version, round_id, by_hash.keys()
        )
        fresh = [by_hash[h] for h in by_hash if h in claimed]
        duplicates = len(readings) - len(fresh)
        return fresh, duplicates

    def _idempotency_replay_payload(
        self,
        batch_key: str,
        calibration: CalibrationProfile,
        ingested: Any,
    ) -> dict[str, Any]:
        """Reject a replayed batch_key whose payload digest no longer matches."""
        from .furnace_snap_store import IdempotencyConflictError

        self._store.commit_batch(
            batch_key=batch_key,
            calibration_version=calibration.version,
            watermark_ts_ms=ingested.watermark_ts_ms,
            active_count=ingested.stats.active_count,
            masked_count=ingested.stats.masked_count,
            digest=ingested.canonical_digest,
            payload={},
        )
        raise IdempotencyConflictError(
            f"Conflicting digest for duplicate batch_key={batch_key}"
        )

    def _apply_round_draw_steps(
        self,
        round_id: str,
        round_seq: int,
        shard_zones: tuple[str, ...],
        calibration: CalibrationProfile,
        expected_zones: Iterable[str] | None,
        now_ts_ms: int | None,
    ) -> tuple[dict[str, Any] | None, dict[str, Any]]:
        """Decide and fire at most one absolute draw adjustment per zone for this round.

        Zones are visited in descending severity order so the zone that most likely drives
        the inter-zone spread takes the actuator first. Each zone's target is an absolute
        speed derived from that zone's accumulated round samples and the round's persisted
        sequence number, so delivering more shards of the same round refines the target
        toward the whole-batch equivalent and can never double-apply.
        """
        blocked = set(self._last_drift_report.quarantined_zones)
        pending = self._accumulator.pending_zones(round_id)
        ordered_zones = tuple(
            zone
            for zone in sorted(
                pending,
                key=lambda z: (
                    -self._last_drift_report.zone_severity_scores.get(z, 0.0),
                    z,
                ),
            )
            if zone not in blocked
        )

        round_started = self._round_started_ts_ms.get(round_id)
        clock = int(time.time() * 1000) if now_ts_ms is None else int(now_ts_ms)
        # ``expected`` is the full zone roster this round should cover (e.g. all four zones
        # of the bushing); ``present`` is what has actually reported so far.
        expected = set(expected_zones or ())
        expected |= set(self._round_zone_order.get(round_id, ()))
        expected |= set(self._accumulator.pending_sample_counts())
        present = set(self._round_zone_order.get(round_id, ()))
        present |= set(shard_zones)
        if not expected_zones:
            expected |= present

        gain = self._accumulator.gain_for_round_seq(round_seq)
        targets = {
            zone: self._accumulator.target_speed(zone, round_id, gain)[0]
            for zone in ordered_zones
        }

        decisions: dict[str, Any] = {}
        applied: dict[str, float] = {}
        applied_bases: dict[str, float] = {}
        for zone in ordered_zones:
            # Lock in the pre-round base the first time this round touches the zone, before
            # any setpoint moves, so a later shard or a restart still computes from it.
            self._round_base_for(zone, round_id)
            decision = self._accumulator.decide_zone(
                zone,
                round_id,
                gain=gain,
                expected_zones=expected,
                present_zones=present,
                round_started_ts_ms=round_started,
                now_ts_ms=clock,
                extra_speeds=targets,
            )
            decisions[zone] = decision.to_dict()
            if decision.should_apply:
                applied[zone] = targets[zone]
                applied_bases[zone] = self._accumulator.round_base(round_id, zone)
                present.add(zone)

        if not applied:
            snapshot = self._accumulator.snapshot()
            previously_applied = self._store.applied_zone_speeds(
                calibration.version, round_id
            )
            if previously_applied:
                skipped = {
                    zone: {
                        "action": "apply",
                        "should_apply": True,
                        "applied": False,
                        "reason_code": "zone_already_applied",
                        "reason": (
                            f"本区在本轮 {round_id} 已按相同读数调速，"
                            f"重复/重试/并行上报不改变调速结果。"
                        ),
                        "zone": zone,
                        "round_key": round_id,
                        "window_remaining_ms": 0,
                        "pending_neighbor_zones": [],
                        "projected_spread_mps": 0.0,
                        "projected_zone_speed_mps": previously_applied[zone],
                    }
                    for zone in sorted(ordered_zones)
                }
                merged = {**decisions, **skipped}
                return {
                    "calibration_version": calibration.version,
                    "round_key": round_id,
                    "round_seq": round_seq,
                    "effective_gain": gain,
                    "applied_zones": [],
                    "skipped_applied_zones": sorted(skipped),
                    "zone_draw_speeds_mps": dict(snapshot.zone_draw_speeds_mps),
                    "pending_sample_counts": dict(snapshot.pending_sample_counts),
                    "window_decisions": merged,
                }, merged
            return None, decisions

        _, unchanged = self._store.record_zone_applications(
            calibration_version=calibration.version,
            batch_key=round_id,
            step_index=round_seq,
            zone_speeds=applied,
            zone_bases=applied_bases,
            round_states=self._accumulator.round_state(round_id),
        )
        for zone in sorted(applied):
            self._accumulator.mark_zone_applied(zone, round_id, applied[zone])
            if zone in unchanged:
                decisions[zone] = {
                    **decisions[zone],
                    "action": "apply",
                    "applied": False,
                    "reason_code": "zone_already_applied",
                    "reason": (
                        f"本区在本轮 {round_id} 已按同一读数调速，重复/重试/并行上报不再生效。"
                    ),
                }
            else:
                decisions[zone] = {**decisions[zone], "applied": True}

        snapshot = self._accumulator.snapshot()
        step_payload = {
            "calibration_version": calibration.version,
            "round_key": round_id,
            "round_seq": round_seq,
            "effective_gain": gain,
            "applied_zones": sorted(z for z in applied if z not in unchanged),
            "skipped_applied_zones": sorted(unchanged),
            "zone_draw_speeds_mps": dict(snapshot.zone_draw_speeds_mps),
            "pending_sample_counts": dict(snapshot.pending_sample_counts),
            "window_decisions": decisions,
        }
        return step_payload, decisions

    def _round_base_for(self, zone: str, round_id: str) -> float:
        """Pre-round base speed for a zone, remembered from the first visit of the round."""
        known = self._accumulator.round_base(round_id, zone)
        if known is not None:
            return known
        current = self._accumulator.snapshot().zone_draw_speeds_mps.get(
            zone, self._accumulator.config.base_draw_speed_mps
        )
        self._accumulator.remember_round_base(round_id, zone, current)
        return current

    def _sync_calibration_downstream(self, calibration: CalibrationProfile) -> None:
        """Propagate active calibration profile across norm, tree-fold, and draw-accum."""
        if self._normalizer.config.calibration_version != calibration.version:
            self._normalizer = self._normalizer.with_calibration(
                calibration_version=calibration.version,
                reference_temp_c=calibration.target_temp_c,
            )
        if self._folder.calibration_version != calibration.version:
            self._folder.reset_for_version(calibration.version)
        if self._accumulator.calibration_version != calibration.version:
            self._accumulator.switch_calibration(calibration)
        self._restore_draw_state(calibration)

    def switch_or_revert_version(
        self,
        target_version: int,
        reason: str = "operator_switch",
        invalidate_newer_commits: bool = True,
    ) -> dict[str, Any]:
        """Atomically switch or roll back calibration version and isolate stale state."""
        with self._lock:
            profile, event = self._store.activate_version(
                target_version=target_version,
                reason=reason,
                invalidate_newer_commits=invalidate_newer_commits,
            )
            self._normalizer = self._normalizer.with_calibration(
                calibration_version=profile.version,
                reference_temp_c=profile.target_temp_c,
            )
            self._folder.reset_for_version(profile.version)
            discarded = self._accumulator.switch_calibration(profile)
            self._restore_draw_state(profile)
            self._last_drift_report = DriftFenceReport(calibration_version=profile.version)
            return {
                "active_calibration": profile.to_dict(),
                "rollback_event": event.to_dict(),
                "discarded_pending_micro_batches": discarded,
                "isolated_stale_updates": self._accumulator.isolated_stale_updates,
            }

    def retract_batch(
        self,
        batch_key: str,
        retracted_readings: Iterable[NozzleReading],
        reason: str = "late_shard_retraction",
    ) -> dict[str, Any]:
        """Mark commit RETRACTED in SQLite and subtract retracted frames from tree fold."""
        with self._lock:
            record = self._store.retract_commit(batch_key=batch_key, reason=reason)
            updated_snap = self._folder.retract_readings(retracted_readings)
            calibration = self._store.get_active_calibration()
            self._last_drift_report = self._fence.evaluate(
                zone_states=updated_snap.zones,
                calibration=calibration,
            )
            return {
                "retracted_commit": record.to_dict(),
                "fold_snapshot": updated_snap.to_dict(),
                "drift_report": self._last_drift_report.to_dict(),
            }

    def current_snapshot(self) -> dict[str, Any]:
        """Return full diagnostic state snapshot across store, fold, accumulator, and fence."""
        with self._lock:
            cal = self._store.get_active_calibration()
            commits = self._store.list_commits(limit=10)
            rollbacks = self._store.list_rollbacks(limit=10)
            return {
                "active_calibration": cal.to_dict(),
                "watermark_ts_ms": self._last_watermark_ts_ms,
                "committed_batches": len(self._store.list_commits(status="COMMITTED", limit=500)),
                "fold_snapshot": self._folder.snapshot().to_dict(),
                "draw_accumulator": self._accumulator.snapshot().to_dict(),
                "drift_report": self._last_drift_report.to_dict(),
                "recent_commits": [rec.to_dict() for rec in commits],
                "recent_rollbacks": [ev.to_dict() for ev in rollbacks],
                "draw_decisions": self._last_draw_decisions,
            }

    def run_audit_summary(self, seed: int = 42, item_count: int = 120) -> dict[str, Any]:
        """Run six-regime parity check and transactional fault replay on synthetic frames."""
        with self._lock:
            cal = self._store.get_active_calibration()
            frames = generate_bushing_frames(
                item_count=item_count,
                seed=seed,
                calibration_version=cal.version,
                include_padding=True,
                include_future=True,
            )
            wm = max(f.event_ts_ms for f in frames if not f.frame_id.startswith("FUT-"))
            parity = self._auditor.verify_batch_parity(
                readings=frames,
                calibration=cal,
                watermark_ts_ms=wm,
            )
            fault = self._auditor.verify_fault_replay(seed=seed)
            return {
                "parity_audit": parity.to_dict(),
                "fault_replay": fault.to_dict(),
                "all_passed": parity.all_passed and fault.all_passed,
            }

    def run_demo(self, seed: int = 42) -> dict[str, Any]:
        """Execute end-to-end synthetic basalt bushing demonstration and return JSON report."""
        frames = generate_bushing_frames(
            item_count=120,
            seed=seed,
            include_outliers=True,
            include_padding=True,
            include_future=True,
        )
        wm = max(f.event_ts_ms for f in frames if not f.frame_id.startswith("FUT-"))
        align_result = self.ingest_and_align(
            readings=frames,
            batch_key=f"demo-bushing-{seed}",
            watermark_ts_ms=wm,
        )
        audit = self.run_audit_summary(seed=seed, item_count=80)
        step = align_result["draw_step"] or {}
        return {
            "mode": "demo",
            "active_calibration_version": align_result["calibration_version"],
            "watermark_ts_ms": wm,
            "ingest_stats": align_result["ingest"]["stats"],
            "quarantined_zones": align_result["drift_report"]["quarantined_zones"],
            "fold_digest": align_result["fold_snapshot"]["fold_digest"],
            "parity_max_delta": audit["parity_audit"]["overall_max_delta"],
            "parity_passed": audit["parity_audit"]["all_passed"],
            "fault_replay_passed": audit["fault_replay"]["all_passed"],
            "draw_step": align_result["draw_step"],
            "draw_decisions": align_result["draw_decisions"],
            "draw_speeds_by_zone": step.get("zone_draw_speeds_mps", {}),
            "applied_zones": step.get("applied_zones", []),
        }

    @staticmethod
    def run_benchmark(items: int = 600, batches: int = 12, seed: int = 42) -> dict[str, Any]:
        """Run tracemalloc peak memory and P95 latency benchmark."""
        report = run_memory_benchmark(items=items, batches=batches, seed=seed)
        return report.to_dict()
