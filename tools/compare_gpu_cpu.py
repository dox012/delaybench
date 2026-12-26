"""Compare CPU vs GPU benchmark results (results/oss vs results/oss_cuda).

Usage:
  python tools/compare_gpu_cpu.py [--out results/gpu_vs_cpu.md]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from delaybench.stats import percentile  # noqa: E402


def load_dir(path: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    if path.exists():
        for fp in sorted(path.glob("*.json")):
            try:
                d = json.loads(fp.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            mid = d.get("model", {}).get("id")
            if mid:
                out[mid] = d
    return out


def p50_p95(records: list[dict], key: str):
    vals = [r[key] for r in records if r.get(key) is not None]
    if not vals:
        return None, None
    return round(percentile(vals, 0.5), 1), round(percentile(vals, 0.95), 1)


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 4) if xs else None


def fmt(v, digits=0):
    if v is None:
        return "—"
    return f"{v:,.{digits}f}"


def signed(v, digits=0):
    if v is None:
        return "—"
    if abs(v) < (0.5 if digits == 0 else 0.005):
        return "0"
    return ("+" if v > 0 else "−") + f"{abs(v):,.{digits}f}"


def compare_streaming(cpu: dict[str, dict], gpu: dict[str, dict]) -> tuple[list[str], dict]:
    lines = [
        "| Model | Langs | CPU first P50 ms | GPU first P50 ms | CPU EOS P50 ms | GPU EOS P50 ms | Δ EOS P50 | CPU EOS P95 ms | GPU EOS P95 ms | CPU RTF | GPU RTF | RTF speedup |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    stats = {"delta_eos": [], "delta_first": [], "rtf_speedup": [], "worse_eos": 0, "better_eos": 0, "acc_changed": 0}
    for mid in cpu:
        if mid not in gpu:
            continue
        c, g = cpu[mid], gpu[mid]
        cid = c["model"]["id"]
        langs = "+".join(c["model"].get("langs", []))
        cfp, _ = p50_p95(c["records"], "first_partial_ms")
        gfp, _ = p50_p95(g["records"], "first_partial_ms")
        ceos, ceos95 = p50_p95(c["records"], "eos_to_complete_ms")
        geos, geos95 = p50_p95(g["records"], "eos_to_complete_ms")
        crtf = mean(r.get("compute_rtf") for r in c["records"])
        grtf = mean(r.get("compute_rtf") for r in g["records"])
        cerr = mean(r.get("error_rate") for r in c["records"])
        gerr = mean(r.get("error_rate") for r in g["records"])
        deos = None if ceos is None or geos is None else round(geos - ceos, 1)
        dfirst = None if cfp is None or gfp is None else round(gfp - cfp, 1)
        sp = round(crtf / grtf, 2) if crtf and grtf else None
        if deos is not None:
            stats["delta_eos"].append(deos)
            if deos > 0:
                stats["worse_eos"] += 1
            elif deos < 0:
                stats["better_eos"] += 1
        if dfirst is not None:
            stats["delta_first"].append(dfirst)
        if sp is not None:
            stats["rtf_speedup"].append(sp)
        if cerr != gerr:
            stats["acc_changed"] += 1
        lines.append(
            f"| {mid} | {langs} | {fmt(cfp)} | {fmt(gfp)} | {fmt(ceos)} | {fmt(geos)} | "
            f"{signed(deos)} | {fmt(ceos95)} | {fmt(geos95)} | {fmt(crtf,3)} | {fmt(grtf,3)} | "
            f"{'—' if sp is None else f'{sp:.2f}×'} |"
        )
    return lines, stats


def compare_offline(cpu: dict[str, dict], gpu: dict[str, dict]) -> tuple[list[str], dict]:
    lines = [
        "| Model | Langs | CPU decode P50 ms | GPU decode P50 ms | Δ P50 | CPU decode P95 ms | GPU decode P95 ms | CPU RTF | GPU RTF | RTF speedup | Err CPU → GPU |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    stats = {"delta": [], "rtf_speedup": [], "acc_changed": 0}
    for mid in cpu:
        if mid not in gpu:
            continue
        c, g = cpu[mid], gpu[mid]
        langs = "+".join(c["model"].get("langs", []))
        cd = c["summary"]["decode_ms"]
        gd = g["summary"]["decode_ms"]
        crtf = c["summary"]["compute_rtf"]["mean"]
        grtf = g["summary"]["compute_rtf"]["mean"]
        cerr = mean(r.get("error_rate") for r in c["records"])
        gerr = mean(r.get("error_rate") for r in g["records"])
        d = round(gd["p50_ms"] - cd["p50_ms"], 1)
        stats["delta"].append(d)
        sp = round(crtf / grtf, 2) if crtf and grtf else None
        if sp is not None:
            stats["rtf_speedup"].append(sp)
        if cerr != gerr:
            stats["acc_changed"] += 1
        lines.append(
            f"| {mid} | {langs} | {fmt(cd['p50_ms'])} | {fmt(gd['p50_ms'])} | {signed(d)} | "
            f"{fmt(cd['p95_ms'])} | {fmt(gd['p95_ms'])} | {fmt(crtf,3)} | {fmt(grtf,3)} | "
            f"{'—' if sp is None else f'{sp:.2f}×'} | {fmt(cerr*100,1)}% → {fmt(gerr*100,1)}% |"
        )
    return lines, stats


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    cpu_s = load_dir(ROOT / "results/oss")
    gpu_s = load_dir(ROOT / "results/oss_cuda")
    cpu_o = load_dir(ROOT / "results/oss_offline")
    gpu_o = load_dir(ROOT / "results/oss_offline_cuda")
    s_lines, s_stats = compare_streaming(cpu_s, gpu_s)
    o_lines, o_stats = compare_offline(cpu_o, gpu_o)
    out = [
        "# CPU vs GPU — DelayBench open-source ASR",
        "",
        "GPU: NVIDIA GeForce RTX 4070 12 GB, sherpa-onnx 2.0.4+cuda12.cudnn9, CUDA 12.9 pip runtime, cuDNN 9.29.",
        "Same probes, 100 ms real-time replay, trailing-silence flush and scoring as the CPU runs.",
        "Δ = GPU − CPU (negative means GPU is faster). Single trial per probe.",
        "",
        "## Streaming models",
        "",
        *s_lines,
        "",
        f"Streaming: {len(s_stats['delta_eos'])} models compared; EOS P50 faster on GPU: {s_stats['better_eos']}, "
        f"slower on GPU: {s_stats['worse_eos']}, accuracy changed: {s_stats['acc_changed']}.",
        "",
        "## Offline models",
        "",
        *o_lines,
        "",
        f"Offline: {len(o_stats['delta'])} models compared; decode P50 faster on GPU: "
        f"{sum(1 for d in o_stats['delta'] if d < 0)}, slower on GPU: {sum(1 for d in o_stats['delta'] if d > 0)}, "
        f"accuracy changed: {o_stats['acc_changed']}.",
        "",
    ]
    text = "\n".join(out)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"wrote {args.out}")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
