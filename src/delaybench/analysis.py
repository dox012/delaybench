"""Curve fitting and bucket summaries for delay reports."""

from __future__ import annotations

import math
import statistics as st
from collections import defaultdict
from typing import Any

from .stats import summarize

DURATION_BUCKET_EDGES_S = (0.0, 1.5, 3.0, 5.0)


def fit_linear(
    xs: list[float | None], ys: list[float | None]
) -> dict[str, float | int | None]:
    """Ordinary least-squares fit of y = intercept + slope * x.

    Returns None for coefficients when there is no variation in x. The fit is
    usually run on per-probe means so every probe gets equal weight.
    """
    pairs = [
        (float(x), float(y))
        for x, y in zip(xs, ys)
        if x is not None and y is not None
    ]
    n = len(pairs)
    if n < 2:
        return {
            "n": n,
            "slope": None,
            "intercept": None,
            "r2": None,
            "pearson": None,
            "residual_stdev": None,
        }
    mean_x = st.fmean(x for x, _ in pairs)
    mean_y = st.fmean(y for _, y in pairs)
    sxx = sum((x - mean_x) ** 2 for x, _ in pairs)
    syy = sum((y - mean_y) ** 2 for _, y in pairs)
    sxy = sum((x - mean_x) * (y - mean_y) for x, y in pairs)
    if sxx == 0:
        return {
            "n": n,
            "slope": None,
            "intercept": round(mean_y, 2),
            "r2": None,
            "pearson": None,
            "residual_stdev": None,
        }
    slope = sxy / sxx
    intercept = mean_y - slope * mean_x
    residuals = [y - (intercept + slope * x) for x, y in pairs]
    ss_res = sum(r * r for r in residuals)
    r2 = 1.0 - ss_res / syy if syy > 0 else None
    pearson = sxy / math.sqrt(sxx * syy) if syy > 0 else None
    return {
        "n": n,
        "slope": round(slope, 4),
        "intercept": round(intercept, 2),
        "r2": round(r2, 4) if r2 is not None else None,
        "pearson": round(pearson, 4) if pearson is not None else None,
        "residual_stdev": round(st.stdev(residuals), 2) if len(residuals) > 1 else 0.0,
    }


def _bucket_defs(edges_s: tuple[float, ...]) -> list[tuple[str, float, float | None]]:
    edges = sorted(float(e) for e in edges_s)
    if not edges:
        raise ValueError("need at least one duration bucket edge")
    out: list[tuple[str, float, float | None]] = []
    for i, lo in enumerate(edges):
        hi = edges[i + 1] if i + 1 < len(edges) else None
        label = f"{lo:g}-{hi:g}s" if hi is not None else f"{lo:g}s+"
        out.append((label, lo, hi))
    return out


def duration_bucket_label(seconds: float, edges_s: tuple[float, ...]) -> str:
    for label, lo, hi in _bucket_defs(edges_s):
        if seconds >= lo and (hi is None or seconds < hi):
            return label
    return _bucket_defs(edges_s)[-1][0]


def build_asr_duration_curve(
    records: list[dict[str, Any]],
    edges_s: tuple[float, ...] = DURATION_BUCKET_EDGES_S,
) -> dict[str, Any]:
    """Summarize ASR latency as a function of audio duration.

    Regression is fit on per-probe means so each probe contributes equally;
    bucket statistics pool every successful trial in that duration band.
    """
    ok = [
        r
        for r in records
        if r.get("ok")
        and r.get("latency_ms") is not None
        and r.get("audio_ms") is not None
    ]
    by_probe: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in ok:
        by_probe[rec["probe_id"]].append(rec)

    points: list[dict[str, Any]] = []
    for probe_id, rows in by_probe.items():
        duration_ms = float(st.fmean(r["audio_ms"] for r in rows))
        lat = summarize(r["latency_ms"] for r in rows)
        points.append(
            {
                "probe_id": probe_id,
                "category": rows[0].get("category", ""),
                "audio_s": round(duration_ms / 1000.0, 3),
                "audio_ms": round(duration_ms, 1),
                "n": len(rows),
                "p50_ms": lat["p50_ms"],
                "p95_ms": lat["p95_ms"],
                "mean_ms": lat["mean_ms"],
            }
        )
    points.sort(key=lambda p: (p["audio_s"], p["probe_id"]))
    fit = fit_linear(
        [p["audio_s"] for p in points],
        [p["mean_ms"] for p in points],
    )

    buckets: list[dict[str, Any]] = []
    for label, lo, hi in _bucket_defs(edges_s):
        rows = [
            r
            for r in ok
            if lo <= r["audio_ms"] / 1000.0 and (hi is None or r["audio_ms"] / 1000.0 < hi)
        ]
        if not rows:
            continue
        lat = summarize(r["latency_ms"] for r in rows)
        mean_audio_s = st.fmean(r["audio_ms"] for r in rows) / 1000.0
        fit_ms = None
        if fit["slope"] is not None and fit["intercept"] is not None:
            fit_ms = round(fit["intercept"] + fit["slope"] * mean_audio_s, 1)
        buckets.append(
            {
                "bucket": label,
                "lo_s": lo,
                "hi_s": hi,
                "probes": len({r["probe_id"] for r in rows}),
                "n": len(rows),
                "mean_audio_s": round(mean_audio_s, 3),
                "latency_ms": lat,
                "fit_ms": fit_ms,
            }
        )
    return {"fit": fit, "buckets": buckets, "points": points}


def build_tts_length_curve(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize TTS TTFA and stream time against text length."""
    ok = [
        r
        for r in records
        if r.get("ok") and r.get("text_chars") is not None
    ]
    by_probe: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in ok:
        by_probe[rec["probe_id"]].append(rec)

    probes: list[dict[str, Any]] = []
    for probe_id, rows in by_probe.items():
        audible = [r for r in rows if r.get("audible") and r.get("latency_ms") is not None]
        ttfa = summarize(r["latency_ms"] for r in audible)
        first = summarize(r["first_audio_ms"] for r in audible)
        lead = summarize(r["leading_silence_ms"] for r in audible)
        total = summarize(r["total_ms"] for r in rows)
        audio = summarize(r["audio_ms"] for r in rows)
        rtf = summarize(r["rtf"] for r in rows)
        probes.append(
            {
                "probe_id": probe_id,
                "category": rows[0].get("category", ""),
                "text_chars": int(rows[0]["text_chars"]),
                "n": len(rows),
                "ttfa_p50_ms": ttfa["p50_ms"],
                "ttfa_p95_ms": ttfa["p95_ms"],
                "ttfa_mean_ms": ttfa["mean_ms"],
                "first_audio_p50_ms": first["p50_ms"],
                "leading_silence_p50_ms": lead["p50_ms"],
                "audio_p50_ms": audio["p50_ms"],
                "total_p50_ms": total["p50_ms"],
                "total_p95_ms": total["p95_ms"],
                "total_mean_ms": total["mean_ms"],
                "rtf_p50": rtf["p50_ms"],
            }
        )
    probes.sort(key=lambda p: (p["text_chars"], p["probe_id"]))

    fit_ttfa = fit_linear(
        [p["text_chars"] for p in probes],
        [p["ttfa_mean_ms"] for p in probes],
    )
    fit_total = fit_linear(
        [p["text_chars"] for p in probes],
        [p["total_mean_ms"] for p in probes],
    )
    if fit_total["slope"] is not None and fit_total["intercept"] is not None:
        for p in probes:
            p["fit_total_ms"] = round(
                fit_total["intercept"] + fit_total["slope"] * p["text_chars"], 1
            )
    else:
        for p in probes:
            p["fit_total_ms"] = None
    return {
        "points": probes,
        "fit_ttfa_ms": fit_ttfa,
        "fit_total_ms": fit_total,
    }
