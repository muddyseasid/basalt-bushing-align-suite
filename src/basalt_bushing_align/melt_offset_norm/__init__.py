"""High-baseline basalt melt temperature offset normalization and moment guards."""

from .facade import MeltOffsetNormalizer, compute_shifted_moments
from .schemas import NormConfig, NormalizedReading, ZoneMomentProfile

__all__ = [
    "MeltOffsetNormalizer",
    "NormConfig",
    "NormalizedReading",
    "ZoneMomentProfile",
    "compute_shifted_moments",
]
