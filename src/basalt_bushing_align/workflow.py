"""Top-level orchestration workflow wiring all seven basalt bushing domain modules."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Iterable

from .bushing_audit_replay import (
    BushingAuditReplayer,
    generate_bushing_frames,
    run_memory_benchmark,
)
from .bushing_tree_fold import BushingTreeFolder
from .draw_rate_accum import DrawRateAccumulator
from .filament_drift_fence import DriftFenceReport, FilamentDriftFence
from .furnace_snap_store import CalibrationProfile, FurnaceSnapStore
from .melt_offset_norm import MeltOffsetNormalizer
from .nozzle_frame_ingest import NozzleFrameIngestor, NozzleReading, WatermarkPolicy


class BushingAlignmentWorkflow:
    """Stateful workflow propagating active calibration versions across all 7 subpackages."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._lock = threading.RLock()
        self._store = FurnaceSnapStore(db_path=db_path)
        active = self._store.get_active_calibration()

        self._ingestor = NozzleFrameIngestor()
        self._normalizer = MeltOffsetNormalizer().with_calibration(
            calibration_version=active.version,
            reference_temp_c=active.target_temp_c,
        )
        self._folder = BushingTreeFolder(calibration_version=active.version)
        self._accumulator = DrawRateAccumulator(calibration=active)
        self._fence = FilamentDriftFence()
        self._auditor = BushingAuditReplayer()

        self._last_drift_report: DriftFenceReport = DriftFenceReport(
            calibration_version=active.version
        )
        self._last_watermark_ts_ms: int = 0
        self._last_step_payload: dict[str, Any] | None = None

    def close(self) -> None:
        """Release underlying SQLite resources."""
        with self._lock:
            self._store.close()

    def active_calibration(self) -> CalibrationProfile:
        """Return currently active calibration profile from SQLite WAL store."""
        with self._lock:
            return self._store.get_active_calibration()

    def ingest_and_align(
        self,
        readings: Iterable[NozzleReading],
        batch_key: str,
        watermark_ts_ms: int,
        apply_draw_step: bool = True,
    ) -> dict[str, Any]:
        """Run full causal ingest -> norm -> tree-fold -> drift-fence -> draw-accum -> commit."""
        with self._lock:
            calibration = self._store.get_active_calibration()
            self._sync_calibration_downstream(calibration)

            policy = WatermarkPolicy(watermark_ts_ms=watermark_ts_ms)
            ingested = self._ingestor.ingest(
                readings=readings,
                batch_key=batch_key,
                policy=policy,
                calibration_version=calibration.version,
            )

            norm_profiles = self._normalizer.normalize_batch(ingested)
            shard_states = self._folder.fold_readings(
                ingested.active_readings,
                calibration_version=calibration.version,
            )

            # Check idempotency against SQLite BEFORE mutating in-memory running fold state
            existing_commits = {
                rec.batch_key: rec for rec in self._store.list_commits(limit=500)
            }
            if batch_key in existing_commits:
                res = self._store.commit_batch(
                    batch_key=batch_key,
                    calibration_version=calibration.version,
                    watermark_ts_ms=watermark_ts_ms,
                    active_count=ingested.stats.active_count,
                    masked_count=ingested.stats.masked_count,
                    digest=ingested.canonical_digest,
                    payload={},
                )
                return {
                    "batch_key": batch_key,
                    "idempotent_replay": res.idempotent_replay,
                    "calibration_version": calibration.version,
                    "commit": res.record.to_dict(),
                    "ingest": ingested.to_summary_dict(),
                    "fold_snapshot": self._folder.snapshot().to_dict(),
                    "drift_report": self._last_drift_report.to_dict(),
                    "draw_step": self._last_step_payload,
                }

            fold_snapshot = self._folder.merge_into_state(shard_states)
            drift_report = self._fence.evaluate(
                zone_states=fold_snapshot.zones,
                calibration=calibration,
                norm_profiles=norm_profiles,
            )
            self._last_drift_report = drift_report
            self._last_watermark_ts_ms = max(self._last_watermark_ts_ms, watermark_ts_ms)

            self._accumulator.accumulate_zones(
                zone_states=shard_states,
                calibration=calibration,
                quarantined_zones=set(drift_report.quarantined_zones),
            )
            step_payload: dict[str, Any] | None = None
            if apply_draw_step:
                step_result = self._accumulator.apply_step()
                step_payload = step_result.to_dict()
                self._last_step_payload = step_payload

            commit_payload = {
                "fold_digest": fold_snapshot.fold_digest,
                "quarantined_zones": list(drift_report.quarantined_zones),
                "step_index": self._accumulator.snapshot().step_index,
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
            }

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
        }

    @staticmethod
    def run_benchmark(items: int = 600, batches: int = 12, seed: int = 42) -> dict[str, Any]:
        """Run tracemalloc peak memory and P95 latency benchmark."""
        report = run_memory_benchmark(items=items, batches=batches, seed=seed)
        return report.to_dict()
