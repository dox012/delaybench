"""Small statistics helpers for delay distributions."""

from __future__ import annotations

import math
import statistics
from collections.abc import Iterable, Sequence


def percentile(values: Sequence[float], q: float) -> float | None:
    """Linear-interpolated percentile, where q is in [0, 1]."""
    if not values:
        return None
    if not 0.0 <= q <= 1.0:
        raise ValueError("q must be between 0 and 1")
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (len(ordered) - 1) * q
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return ordered[lo]
    frac = pos - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def summarize(values: Iterable[float | None]) -> dict[str, float | int | None]:
    """Return count, central tendency, spread and tail percentiles in ms."""
    clean = [float(v) for v in values if v is not None]
    if not clean:
        return {
            "n": 0,
            "mean_ms": None,
            "median_ms": None,
            "p50_ms": None,
            "p75_ms": None,
            "p95_ms": None,
            "p99_ms": None,
            "min_ms": None,
            "max_ms": None,
            "stdev_ms": None,
        }
    return {
        "n": len(clean),
        "mean_ms": round(statistics.fmean(clean), 2),
        "median_ms": round(statistics.median(clean), 2),
        "p50_ms": round(percentile(clean, 0.50), 2),
        "p75_ms": round(percentile(clean, 0.75), 2),
        "p95_ms": round(percentile(clean, 0.95), 2),
        "p99_ms": round(percentile(clean, 0.99), 2),
        "min_ms": round(min(clean), 2),
        "max_ms": round(max(clean), 2),
        "stdev_ms": round(statistics.stdev(clean), 2) if len(clean) > 1 else 0.0,
    }


def mean_or_none(values: Iterable[float | None]) -> float | None:
    clean = [float(v) for v in values if v is not None]
    if not clean:
        return None
    return round(statistics.fmean(clean), 4)
