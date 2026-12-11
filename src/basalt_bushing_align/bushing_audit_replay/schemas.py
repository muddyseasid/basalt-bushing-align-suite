"""Public data contracts for batch parity auditing, fault replay, and benchmarks."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True, slots=True)
class RegimeDelta:
    """Maximum absolute numerical deviation of one execution regime against full-batch baseline."""

    regime: str
    max_temp_mean_delta: float
    max_temp_var_delta: float
    max_grad_delta: float
    max_weight_delta: float
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize single regime comparison."""
        return {
            "regime": self.regime,
            "max_temp_mean_delta": self.max_temp_mean_delta,
            "max_temp_var_delta": self.max_temp_var_delta,
            "max_grad_delta": self.max_grad_delta,
            "max_weight_delta": self.max_weight_delta,
            "passed": self.passed,
        }


@dataclass(frozen=True, slots=True)
class ParityAuditReport:
    """Aggregate report comparing single, micro, full, shuffled, sharded, and padded modes."""

    calibration_version: int
    tolerance: float
    active_frame_count: int
    overall_max_delta: float
    all_passed: bool
    regimes: tuple[RegimeDelta, ...] = field(default_factory=tuple)
    zone_partition_delta: RegimeDelta | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize parity audit report to JSON-compatible dictionary."""
        return {
            "calibration_version": self.calibration_version,
            "tolerance": self.tolerance,
            "active_frame_count": self.active_frame_count,
            "overall_max_delta": self.overall_max_delta,
            "all_passed": self.all_passed,
            "regimes": [item.to_dict() for item in self.regimes],
            "zone_partition_delta": (
                None if self.zone_partition_delta is None
                else self.zone_partition_delta.to_dict()
            ),
        }


@dataclass(frozen=True, slots=True)
class FaultReplayReport:
    """Verification result for late-shard retraction, idempotency, locking, and rollback."""

    retraction_max_delta: float
    retraction_passed: bool
    idempotent_replay_passed: bool
    optimistic_lock_passed: bool
    rollback_isolation_passed: bool
    isolated_stale_updates: int
    all_passed: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize fault-replay verification report."""
        return {
            "retraction_max_delta": self.retraction_max_delta,
            "retraction_passed": self.retraction_passed,
            "idempotent_replay_passed": self.idempotent_replay_passed,
            "optimistic_lock_passed": self.optimistic_lock_passed,
            "rollback_isolation_passed": self.rollback_isolation_passed,
            "isolated_stale_updates": self.isolated_stale_updates,
            "all_passed": self.all_passed,
        }


@dataclass(frozen=True, slots=True)
class BenchmarkReport:
    """Streaming throughput, P95 batch latency, and tracemalloc peak memory metrics."""

    total_items: int
    batch_count: int
    elapsed_ms: float
    throughput_items_per_sec: float
    p95_batch_latency_ms: float
    peak_memory_bytes: int
    zone_state_count: int
    memory_per_item_bytes: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize benchmark metrics to JSON-compatible dictionary."""
        return {
            "total_items": self.total_items,
            "batch_count": self.batch_count,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "throughput_items_per_sec": round(self.throughput_items_per_sec, 2),
            "p95_batch_latency_ms": round(self.p95_batch_latency_ms, 4),
            "peak_memory_bytes": self.peak_memory_bytes,
            "zone_state_count": self.zone_state_count,
            "memory_per_item_bytes": round(self.memory_per_item_bytes, 2),
        }
