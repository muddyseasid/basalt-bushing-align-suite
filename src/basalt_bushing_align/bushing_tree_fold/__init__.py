"""Canonical-key sorted pairwise binary-tree folding with error-free split compensation."""

from .facade import (
    BushingTreeFolder,
    dd_add,
    dd_div,
    dd_from_float,
    dd_mul,
    dd_sub,
    merge_zone_states,
    retract_zone_state,
)
from .schemas import DDPair, FoldSnapshot, ZoneFoldState

__all__ = [
    "BushingTreeFolder",
    "DDPair",
    "FoldSnapshot",
    "ZoneFoldState",
    "dd_add",
    "dd_div",
    "dd_from_float",
    "dd_mul",
    "dd_sub",
    "merge_zone_states",
    "retract_zone_state",
]
