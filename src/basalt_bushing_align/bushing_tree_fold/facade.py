"""Pairwise binary-tree folding with error-free double-double compensation and retraction."""

from __future__ import annotations

import hashlib
from typing import Iterable, Mapping

from basalt_bushing_align.melt_offset_norm.schemas import ZoneMomentProfile
from basalt_bushing_align.nozzle_frame_ingest.schemas import IngestedBatch, NozzleReading

from .schemas import DDPair, FoldSnapshot, ZoneFoldState

_SPLIT_FACTOR = 134217729.0  # 2**27 + 1 for IEEE-754 binary64 error-free split


def _two_sum(a: float, b: float) -> tuple[float, float]:
    s = a + b
    v = s - a
    err = (a - (s - v)) + (b - v)
    return s, err


def _quick_two_sum(a: float, b: float) -> tuple[float, float]:
    s = a + b
    err = b - (s - a)
    return s, err


def _split_float(a: float) -> tuple[float, float]:
    c = _SPLIT_FACTOR * a
    a_hi = c - (c - a)
    a_lo = a - a_hi
    return a_hi, a_lo


def _two_prod(a: float, b: float) -> tuple[float, float]:
    p = a * b
    a_hi, a_lo = _split_float(a)
    b_hi, b_lo = _split_float(b)
    err = ((a_hi * b_hi - p) + a_hi * b_lo + a_lo * b_hi) + a_lo * b_lo
    return p, err


def dd_from_float(value: float) -> DDPair:
    """Wrap an IEEE-754 float64 into a double-double pair."""
    return DDPair(float(value), 0.0)


def dd_add(a: DDPair, b: DDPair) -> DDPair:
    """Add two double-double pairs with full error-free compensation."""
    s1, s2 = _two_sum(a.hi, b.hi)
    t1, t2 = _two_sum(a.lo, b.lo)
    s2 += t1
    s1, s2 = _quick_two_sum(s1, s2)
    s2 += t2
    s1, s2 = _quick_two_sum(s1, s2)
    return DDPair(s1, s2)


def dd_sub(a: DDPair, b: DDPair) -> DDPair:
    """Subtract two double-double pairs."""
    return dd_add(a, DDPair(-b.hi, -b.lo))


def dd_mul(a: DDPair, b: DDPair) -> DDPair:
    """Multiply two double-double pairs using Veltkamp split error-free product."""
    p1, p2 = _two_prod(a.hi, b.hi)
    p2 += a.hi * b.lo + a.lo * b.hi
    s1, s2 = _quick_two_sum(p1, p2)
    return DDPair(s1, s2)


def dd_div(a: DDPair, b: DDPair) -> DDPair:
    """Divide double-double pair a by non-zero double-double pair b."""
    q1 = a.hi / b.hi
    r = dd_sub(a, dd_mul(b, DDPair(q1, 0.0)))
    q2 = r.hi / b.hi
    r = dd_sub(r, dd_mul(b, DDPair(q2, 0.0)))
    q3 = r.hi / b.hi
    s1, s2 = _quick_two_sum(q1, q2)
    return dd_add(DDPair(s1, s2), DDPair(q3, 0.0))


def _empty_zone_state(bushing_zone: str, calibration_version: int) -> ZoneFoldState:
    zero = DDPair(0.0, 0.0)
    return ZoneFoldState(
        bushing_zone=bushing_zone,
        calibration_version=calibration_version,
        count=0,
        temp_mean=zero,
        temp_m2=zero,
        tension_mean=zero,
        tension_m2=zero,
        speed_sum=zero,
        min_temp_c=float("inf"),
        max_temp_c=float("-inf"),
    )


def _reading_to_leaf(reading: NozzleReading, calibration_version: int) -> ZoneFoldState:
    zero = DDPair(0.0, 0.0)
    return ZoneFoldState(
        bushing_zone=reading.bushing_zone,
        calibration_version=calibration_version,
        count=1,
        temp_mean=dd_from_float(reading.melt_temp_c),
        temp_m2=zero,
        tension_mean=dd_from_float(reading.draw_tension_n),
        tension_m2=zero,
        speed_sum=dd_from_float(reading.draw_speed_mps),
        min_temp_c=reading.melt_temp_c,
        max_temp_c=reading.melt_temp_c,
    )


def _merge_moments(
    n_a: int,
    mean_a: DDPair,
    m2_a: DDPair,
    n_b: int,
    mean_b: DDPair,
    m2_b: DDPair,
) -> tuple[DDPair, DDPair]:
    n_total = n_a + n_b
    delta = dd_sub(mean_b, mean_a)
    mean_new = dd_add(mean_a, dd_div(dd_mul(delta, dd_from_float(n_b)), dd_from_float(n_total)))
    weight = dd_div(dd_from_float(n_a * n_b), dd_from_float(n_total))
    cross = dd_mul(dd_mul(delta, delta), weight)
    m2_new = dd_add(dd_add(m2_a, m2_b), cross)
    return mean_new, m2_new


def merge_zone_states(left: ZoneFoldState, right: ZoneFoldState) -> ZoneFoldState:
    """Associatively merge two ZoneFoldState partitions in double-double precision."""
    if left.bushing_zone != right.bushing_zone:
        raise ValueError(
            f"Zone mismatch in merge: {left.bushing_zone} vs {right.bushing_zone}"
        )
    if left.count == 0:
        return right
    if right.count == 0:
        return left

    temp_mean, temp_m2 = _merge_moments(
        left.count, left.temp_mean, left.temp_m2,
        right.count, right.temp_mean, right.temp_m2,
    )
    tension_mean, tension_m2 = _merge_moments(
        left.count, left.tension_mean, left.tension_m2,
        right.count, right.tension_mean, right.tension_m2,
    )
    return ZoneFoldState(
        bushing_zone=left.bushing_zone,
        calibration_version=right.calibration_version,
        count=left.count + right.count,
        temp_mean=temp_mean,
        temp_m2=temp_m2,
        tension_mean=tension_mean,
        tension_m2=tension_m2,
        speed_sum=dd_add(left.speed_sum, right.speed_sum),
        min_temp_c=min(left.min_temp_c, right.min_temp_c),
        max_temp_c=max(left.max_temp_c, right.max_temp_c),
    )


def _retract_moments(
    n_c: int,
    mean_c: DDPair,
    m2_c: DDPair,
    n_b: int,
    mean_b: DDPair,
    m2_b: DDPair,
) -> tuple[DDPair, DDPair]:
    n_a = n_c - n_b
    delta = dd_sub(mean_b, mean_c)
    mean_a = dd_sub(mean_c, dd_div(dd_mul(delta, dd_from_float(n_b)), dd_from_float(n_a)))
    weight = dd_div(dd_from_float(n_c * n_b), dd_from_float(n_a))
    cross = dd_mul(dd_mul(delta, delta), weight)
    m2_a = dd_sub(dd_sub(m2_c, m2_b), cross)
    if m2_a.to_float() < 0.0:
        m2_a = DDPair(0.0, 0.0)
    return mean_a, m2_a


def retract_zone_state(total: ZoneFoldState, retracted: ZoneFoldState) -> ZoneFoldState:
    """Algebraically subtract a retracted shard from total without retaining raw history."""
    if total.bushing_zone != retracted.bushing_zone:
        raise ValueError(
            f"Zone mismatch in retract: {total.bushing_zone} vs {retracted.bushing_zone}"
        )
    if retracted.count == 0:
        return total
    if retracted.count > total.count:
        raise ValueError(
            f"Cannot retract {retracted.count} frames from zone {total.bushing_zone} "
            f"with only {total.count} active frames."
        )
    if retracted.count == total.count:
        return _empty_zone_state(total.bushing_zone, total.calibration_version)

    temp_mean, temp_m2 = _retract_moments(
        total.count, total.temp_mean, total.temp_m2,
        retracted.count, retracted.temp_mean, retracted.temp_m2,
    )
    tension_mean, tension_m2 = _retract_moments(
        total.count, total.tension_mean, total.tension_m2,
        retracted.count, retracted.tension_mean, retracted.tension_m2,
    )
    return ZoneFoldState(
        bushing_zone=total.bushing_zone,
        calibration_version=total.calibration_version,
        count=total.count - retracted.count,
        temp_mean=temp_mean,
        temp_m2=temp_m2,
        tension_mean=tension_mean,
        tension_m2=tension_m2,
        speed_sum=dd_sub(total.speed_sum, retracted.speed_sum),
        min_temp_c=total.min_temp_c,
        max_temp_c=total.max_temp_c,
    )


class BushingTreeFolder:
    """Canonical-key sorted pairwise binary-tree folder with O(Z) stateful streaming merge."""

    def __init__(self, calibration_version: int = 1) -> None:
        self._calibration_version = calibration_version
        self._zones: dict[str, ZoneFoldState] = {}

    @property
    def calibration_version(self) -> int:
        """Current calibration epoch bound to this folder."""
        return self._calibration_version

    def reset_for_version(self, calibration_version: int) -> None:
        """Discard stale zone states when calibration version switches or rolls back."""
        self._calibration_version = calibration_version
        self._zones.clear()

    def fold_readings(
        self,
        readings: Iterable[NozzleReading],
        calibration_version: int | None = None,
    ) -> dict[str, ZoneFoldState]:
        """Fold readings per zone using canonical key order and pairwise binary tree."""
        ver = self._calibration_version if calibration_version is None else calibration_version
        grouped: dict[str, list[NozzleReading]] = {}
        for item in readings:
            if item.is_padding or item.is_plugged or item.retracted or item.is_timeout:
                continue
            grouped.setdefault(item.bushing_zone, []).append(item)

        result: dict[str, ZoneFoldState] = {}
        for zone, items in sorted(grouped.items()):
            ordered = sorted(
                items,
                key=lambda r: (r.bushing_zone, r.tip_index, r.event_ts_ms, r.frame_id),
            )
            layer = [_reading_to_leaf(r, ver) for r in ordered]
            while len(layer) > 1:
                nxt: list[ZoneFoldState] = []
                idx = 0
                limit = len(layer)
                while idx + 1 < limit:
                    nxt.append(merge_zone_states(layer[idx], layer[idx + 1]))
                    idx += 2
                if idx < limit:
                    nxt.append(layer[idx])
                layer = nxt
            result[zone] = layer[0]
        return result

    def merge_into_state(self, shard_states: Mapping[str, ZoneFoldState]) -> FoldSnapshot:
        """Merge folded shard states into the bounded O(Z) running zone accumulator."""
        for zone, state in sorted(shard_states.items()):
            if state.count == 0:
                continue
            if zone in self._zones:
                self._zones[zone] = merge_zone_states(self._zones[zone], state)
            else:
                self._zones[zone] = state
        return self.snapshot()

    def fold_and_merge_batch(self, batch: IngestedBatch) -> FoldSnapshot:
        """Fold an ingested batch via binary tree and merge into running O(Z) state."""
        if batch.calibration_version != self._calibration_version:
            self.reset_for_version(batch.calibration_version)
        shard = self.fold_readings(batch.active_readings, batch.calibration_version)
        return self.merge_into_state(shard)

    def retract_readings(self, readings: Iterable[NozzleReading]) -> FoldSnapshot:
        """Retract a late-invalidated set of readings from running O(Z) zone states."""
        retracted_shards = self.fold_readings(readings, self._calibration_version)
        for zone, shard in sorted(retracted_shards.items()):
            if zone not in self._zones:
                raise ValueError(f"Zone {zone} not present in running fold state.")
            updated = retract_zone_state(self._zones[zone], shard)
            if updated.count == 0:
                del self._zones[zone]
            else:
                self._zones[zone] = updated
        return self.snapshot()

    def verify_against_norm(
        self,
        norm_profiles: Mapping[str, ZoneMomentProfile],
    ) -> float:
        """Return max absolute mean/variance divergence against MeltOffsetNormalizer."""
        max_delta = 0.0
        for zone, profile in norm_profiles.items():
            if profile.is_empty or zone not in self._zones:
                continue
            folded = self._zones[zone]
            max_delta = max(
                max_delta,
                abs(folded.mean_temp_c - profile.mean_c),
                abs(folded.var_temp_c2 - profile.variance_c2),
            )
        return max_delta

    def snapshot(self) -> FoldSnapshot:
        """Build an immutable digest-stamped FoldSnapshot of current O(Z) zone states."""
        hasher = hashlib.sha256()
        hasher.update(f"ver={self._calibration_version};".encode("utf-8"))
        total = 0
        for zone, st in sorted(self._zones.items()):
            total += st.count
            token = (
                f"{zone}:{st.count}:{st.mean_temp_c:.12f}:{st.var_temp_c2:.12f}:"
                f"{st.mean_tension_n:.12f}:{st.mean_speed_mps:.12f};"
            )
            hasher.update(token.encode("utf-8"))
        return FoldSnapshot(
            calibration_version=self._calibration_version,
            total_active_count=total,
            zones=dict(sorted(self._zones.items())),
            fold_digest=hasher.hexdigest(),
        )
