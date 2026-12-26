"""Build the static HTML leaderboard from results/oss/*.json.

Usage:
  python tools/build_leaderboard.py            # writes ./leaderboard.html
  python tools/build_leaderboard.py --out path
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tomllib
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from delaybench.stats import percentile  # noqa: E402

MANIFEST = ROOT / "tools/oss_models.toml"
OFFLINE_MANIFEST = ROOT / "tools/oss_offline_models.toml"
RESULTS_DIR = ROOT / "results/oss"
OFFLINE_RESULTS_DIR = ROOT / "results/oss_offline"
GPU_RESULTS_DIR = ROOT / "results/oss_cuda"
GPU_OFFLINE_RESULTS_DIR = ROOT / "results/oss_offline_cuda"
TEMPLATE = ROOT / "tools/leaderboard_template.html"

SHORT_NAMES = {
    "x-asr-160ms": "X-ASR 160ms",
    "x-asr-480ms": "X-ASR 480ms",
    "x-asr-960ms": "X-ASR 960ms",
    "zipformer-zh-2025-06-30": "Zipformer zh 2025-06",
    "zipformer-ctc-zh-2025-06-30": "Zipformer-CTC zh 2025-06",
    "zipformer-small-ctc-zh-2025-04-01": "Zipformer-small CTC zh",
    "zipformer-multi-zh-hans-2023-12-13": "Zipformer multi-zh-hans",
    "zipformer-bilingual-zh-en-2023-02-20": "Zipformer zh-en 2023-02",
    "zipformer-zh-14M-2023-02-23": "Zipformer zh 14M",
    "conformer-zh-2023-05-23": "Conformer zh 2023-05",
    "zipformer-zh-xlarge-2025-06-30": "Zipformer zh xlarge",
    "paraformer-bilingual-zh-en": "Paraformer zh-en",
    "paraformer-trilingual-zh-yue-en": "Paraformer zh-yue-en",
    "nemo-fastconformer-en-80ms": "NeMo FastConformer en 80ms",
    "nemo-fastconformer-en-480ms": "NeMo FastConformer en 480ms",
    "nemotron-streaming-en-0.6b": "Nemotron streaming en 0.6B",
    "qwen3-asr-0.6b-int8": "Qwen3-ASR 0.6B (int8)",
    "funasr-nano-int8": "Fun-ASR-Nano 800M (int8)",
    "sensevoice-small-int8": "SenseVoice-Small (int8)",
    "dolphin-base-ctc-int8": "Dolphin base CTC (int8)",
    "whisper-tiny-int8": "Whisper tiny (int8)",
    "paraformer-zh-offline-int8": "Paraformer-zh offline (int8)",
    "zipformer-en-20M-2023-02-17": "Zipformer en 20M",
    "zipformer-en-2023-06-26": "Zipformer en 2023-06",
    "nemo-fastconformer-ctc-en-80ms": "NeMo FastConformer CTC en 80ms",
    "nemo-fastconformer-ctc-en-480ms": "NeMo FastConformer CTC en 480ms",
    "zipformer-multilingual-2025-02-10": "Zipformer multilingual 2025-02",
    "qwen3-asr-1.7b-int8": "Qwen3-ASR 1.7B (int8)",
    "fire-red-asr-large-zh_en-int8": "FireRedASR large zh-en (int8)",
    "whisper-small-int8": "Whisper small (int8)",
    "dolphin-small-ctc-int8": "Dolphin small CTC (int8)",
    "nemo-fastconformer-ctc-en-1040ms": "NeMo FastConformer CTC en 1040ms",
    "paraformer-zh-2025-10-07": "Paraformer-zh 2025-10 (int8)",
    "paraformer-zh-small-2024-03-09": "Paraformer-zh small (int8)",
    "telespeech-ctc-zh-int8": "TeleSpeech-CTC zh (int8)",
    "moonshine-base-en-int8": "Moonshine base en (int8)",
    "omnilingual-300m-ctc-int8": "Omnilingual ASR 300M (int8)",
    "cohere-transcribe-2.0-nano-int8": "Cohere Transcribe 2.0 nano (int8)",
    "whisper-base-int8": "Whisper base (int8)",
    "moonshine-tiny-en-int8": "Moonshine tiny en (int8)",
    "medasr-ctc-en-int8": "MedASR CTC en (int8)",
    "kroko-en-2025-08-06": "Kroko streaming en",
    "zipformer-ctc-zh-2025-07-03": "Zipformer-CTC zh 2025-07",
    "zipformer-ctc-small-zh-2025-07-16": "Zipformer-CTC small zh 2025-07",
    "paraformer-bilingual-zh-en-offline": "Paraformer bilingual zh-en (offline)",
    "parakeet-tdt-0.6b-v3-int8": "Parakeet TDT 0.6B v3 (int8)",
    "zipformer-ctc-zh-xlarge-2025-06-30": "Zipformer-CTC zh xlarge",
    "nemo-fastconformer-transducer-en-1040ms": "NeMo FastConformer en 1040ms",
    "conformer-en-2023-05-09": "Conformer en 2023-05",
    "paraformer-trilingual-zh-yue-en-offline": "Paraformer trilingual (offline)",
    "parakeet-tdt-0.6b-redux-int8": "Parakeet TDT 0.6B redux (int8)",
    "omnilingual-1b-ctc-int8": "Omnilingual ASR 1B (int8)",
    "paraformer-zh-2024-03-09": "Paraformer-zh 2024-03 (int8)",
}


def load_manifest(path: Path = MANIFEST) -> list[dict]:
    with path.open("rb") as fh:
        return tomllib.load(fh).get("model", [])


def mean_or_none(xs: list[float]) -> float | None:
    return round(sum(xs) / len(xs), 4) if xs else None


def group_metrics(records: list[dict]) -> dict:
    eos = [r["eos_to_complete_ms"] for r in records if r.get("eos_to_complete_ms") is not None]
    first = [r["first_partial_ms"] for r in records if r.get("first_partial_ms") is not None]
    rtfs = [r["compute_rtf"] for r in records if r.get("compute_rtf") is not None]
    wall = sum(r.get("wall_s", 0.0) for r in records)
    compute = sum(r.get("compute_ms", 0.0) for r in records) / 1000.0
    return {
        "n": len(records),
        "error_mean": mean_or_none([r["error_rate"] for r in records]),
        "cer_mean": mean_or_none([r["cer"] for r in records]),
        "wer_mean": mean_or_none([r["wer"] for r in records]),
        "exact_rate": mean_or_none([1.0 if r.get("exact_match") else 0.0 for r in records]),
        "first_partial_p50": round(percentile(first, 0.50), 1) if first else None,
        "first_partial_p95": round(percentile(first, 0.95), 1) if first else None,
        "first_partial_missing": len(records) - len(first),
        "eos_p50": round(percentile(eos, 0.50), 1) if eos else None,
        "eos_p95": round(percentile(eos, 0.95), 1) if eos else None,
        "eos_missing": len(records) - len(eos),
        "completed_at_flush": sum(1 for r in records if r.get("completed_phase") == "finalize"),
        "completed_in_speech": sum(1 for r in records if r.get("completed_phase") == "speech"),
        "completed_in_tail": sum(1 for r in records if r.get("completed_phase") == "tail"),
        "rtf_mean": mean_or_none(rtfs),
        "cpu_load": round(compute / wall, 4) if wall else None,
        "total_audio_s": round(sum(r.get("audio_ms", 0.0) for r in records) / 1000.0, 2),
    }


def coverage_of(langs: list[str]) -> str:
    if "zh" in langs and "en" in langs:
        return "bilingual"
    if "zh" in langs:
        return "zh"
    return "en"


def collect_offline() -> tuple[list[dict], list[dict], set[str]]:
    manifest = load_manifest(OFFLINE_MANIFEST) if OFFLINE_MANIFEST.exists() else []
    m_by_id = {m["id"]: m for m in manifest}
    models = []
    seen = set()
    if OFFLINE_RESULTS_DIR.exists():
        for path in sorted(OFFLINE_RESULTS_DIR.glob("*.json")):
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if payload.get("track") != "oss_offline_asr":
                continue
            meta = payload["model"]
            mid = meta["id"]
            seen.add(mid)
            records = payload.get("records", [])
            zh = [r for r in records if r["language"] == "zh"]
            en = [r for r in records if r["language"] == "en"]
            langs = meta.get("langs", [])
            cfg = payload.get("config", {})
            summary = payload.get("summary", {})
            models.append(
                {
                    "id": mid,
                    "name": meta.get("name", mid),
                    "short": SHORT_NAMES.get(mid, mid),
                    "coverage": coverage_of(langs),
                    "langs": langs,
                    "kind": meta.get("kind", ""),
                    "notes": meta.get("notes", m_by_id.get(mid, {}).get("notes", "")),
                    "source": meta.get("source", ""),
                    "created_at": payload.get("created_at", ""),
                    "config": {
                        "threads": cfg.get("threads"),
                        "repeats": cfg.get("repeats"),
                    },
                    "zh": group_metrics(zh),
                    "en": group_metrics(en),
                    "all": group_metrics(records),
                    "decode_p50": summary.get("decode_ms", {}).get("p50_ms"),
                    "decode_p95": summary.get("decode_ms", {}).get("p95_ms"),
                    "decode_mean": summary.get("decode_ms", {}).get("mean_ms"),
                    "rtf_mean": summary.get("compute_rtf", {}).get("mean"),
                    "load_s": summary.get("load_s"),
                }
            )
    models.sort(
        key=lambda m: (m["decode_p50"] if m["decode_p50"] is not None else 1e12, m["id"])
    )
    pending = [
        {
            "id": m["id"],
            "name": m.get("name", m["id"]),
            "track": "offline",
            "has_files": all(
                (ROOT / m["dir"] / m[field]).exists()
                for field in (
                    "conv_frontend", "encoder", "decoder", "tokenizer", "tokens",
                    "model", "encoder_adaptor", "llm", "embedding",
                )
                if m.get(field) is not None
            ),
        }
        for m in manifest
        if m["id"] not in seen
    ]
    return models, pending, seen


def collect() -> dict:
    manifest = load_manifest()
    m_by_id = {m["id"]: m for m in manifest}
    models = []
    seen = set()
    for path in sorted(RESULTS_DIR.glob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if payload.get("track") != "oss_streaming_asr":
            continue
        meta = payload["model"]
        mid = meta["id"]
        seen.add(mid)
        records = payload.get("records", [])
        zh = [r for r in records if r["language"] == "zh"]
        en = [r for r in records if r["language"] == "en"]
        langs = meta.get("langs", [])
        if "zh" in langs and "en" in langs:
            coverage = "bilingual"
        elif "zh" in langs:
            coverage = "zh"
        else:
            coverage = "en"
        m_manifest = m_by_id.get(mid, {})
        cfg = payload.get("config", {})
        models.append(
            {
                "id": mid,
                "name": meta.get("name", mid),
                "short": SHORT_NAMES.get(mid, mid),
                "coverage": coverage,
                "langs": langs,
                "kind": meta.get("kind", ""),
                "chunk_ms": meta.get("chunk_ms"),
                "notes": meta.get("notes", m_manifest.get("notes", "")),
                "source": meta.get("source", ""),
                "config": {
                    "chunk_ms": cfg.get("chunk_ms"),
                    "tail_silence_ms": cfg.get("tail_silence_ms"),
                    "threads": cfg.get("threads"),
                    "repeats": cfg.get("repeats"),
                },
                "created_at": payload.get("created_at", ""),
                "zh": group_metrics(zh),
                "en": group_metrics(en),
                "all": group_metrics(records),
            }
        )
    models.sort(key=lambda m: (m["zh"]["eos_p50"] if m["zh"]["eos_p50"] is not None else 1e12, m["id"]))
    pending = [
        {
            "id": m["id"],
            "name": m.get("name", m["id"]),
            "track": "streaming",
            "has_files": all(
                (ROOT / m["dir"] / m[field]).exists()
                for field in ("tokens", "encoder", "decoder", "joiner", "model")
                if m.get(field) is not None
            ),
        }
        for m in manifest
        if m["id"] not in seen
    ]
    offline_models, offline_pending, _ = collect_offline()
    pending.extend(offline_pending)

    def read_dir(path: Path) -> dict[str, dict]:
        out: dict[str, dict] = {}
        if path.exists():
            for fp in sorted(path.glob("*.json")):
                try:
                    payload = json.loads(fp.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                mid = payload.get("model", {}).get("id")
                if mid:
                    out[mid] = payload
        return out

    def delta(a, b):
        if a is None or b is None:
            return None
        return round(b - a, 1)

    def speedup(a, b):
        if not a or not b:
            return None
        return round(a / b, 2)

    gpu_stream_raw = read_dir(GPU_RESULTS_DIR)
    gpu_offline_raw = read_dir(GPU_OFFLINE_RESULTS_DIR)

    stream_cmp = []
    for m in models:
        g = gpu_stream_raw.get(m["id"])
        if not g:
            continue
        ga = group_metrics(g.get("records", []))
        ca = m["all"]
        stream_cmp.append({
            "id": m["id"], "short": m["short"], "name": m["name"],
            "coverage": m["coverage"], "langs": m["langs"],
            "cpu_first": ca["first_partial_p50"], "gpu_first": ga["first_partial_p50"],
            "delta_first": delta(ca["first_partial_p50"], ga["first_partial_p50"]),
            "cpu_eos": ca["eos_p50"], "gpu_eos": ga["eos_p50"],
            "delta_eos": delta(ca["eos_p50"], ga["eos_p50"]),
            "cpu_eos95": ca["eos_p95"], "gpu_eos95": ga["eos_p95"],
            "delta_eos95": delta(ca["eos_p95"], ga["eos_p95"]),
            "cpu_rtf": ca["rtf_mean"], "gpu_rtf": ga["rtf_mean"],
            "rtf_speedup": speedup(ca["rtf_mean"], ga["rtf_mean"]),
            "cpu_err": ca["error_mean"], "gpu_err": ga["error_mean"],
            "cpu_load": ca["cpu_load"], "gpu_load": ga["cpu_load"],
            "n": ca["n"],
        })

    offline_cmp = []
    for m in offline_models:
        g = gpu_offline_raw.get(m["id"])
        if not g:
            continue
        gs = g.get("summary", {})
        gdec = gs.get("decode_ms", {})
        g_rtf = gs.get("compute_rtf", {}).get("mean")
        ga = group_metrics(g.get("records", []))
        offline_cmp.append({
            "id": m["id"], "short": m["short"], "name": m["name"],
            "coverage": m["coverage"], "langs": m["langs"],
            "cpu_dec50": m["decode_p50"], "gpu_dec50": gdec.get("p50_ms"),
            "delta_dec50": delta(m["decode_p50"], gdec.get("p50_ms")),
            "cpu_dec95": m["decode_p95"], "gpu_dec95": gdec.get("p95_ms"),
            "cpu_rtf": m["rtf_mean"], "gpu_rtf": g_rtf,
            "rtf_speedup": speedup(m["rtf_mean"], g_rtf),
            "cpu_err": m["all"]["error_mean"], "gpu_err": ga["error_mean"],
            "n": m["all"]["n"],
        })

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "models": models,
        "offline": offline_models,
        "pending": pending,
        "gpu_compare": {
            "streaming": stream_cmp,
            "offline": offline_cmp,
            "streaming_done": len(gpu_stream_raw),
            "offline_done": len(gpu_offline_raw),
        },
    }


def render_models_md(data: dict) -> str:
    lines = [
        "# DelayBench — Tested Models & Links",
        "",
        "Generated by `tools/build_leaderboard.py`. Leaderboard: https://dox012.github.io/delaybench/ "
        "(repo: https://github.com/dox012/delaybench).",
        "",
        f"**{len(data['models'])} streaming configs + {len(data['offline'])} offline models** "
        "(Chinese / English). Model files are downloaded to `models/` (gitignored) via `tools/fetch_oss_models.py`.",
        "",
        "## Streaming ASR models",
        "",
        "| Model | ID | Kind | Langs | Source | Notes |",
        "|---|---|---|---|---|---|",
    ]
    for m in data["models"]:
        src = f"[HuggingFace]({m['source']})" if m.get("source") else "—"
        notes = (m.get("notes") or "").replace("|", "\\|")
        lines.append(
            f"| {m['name']} | `{m['id']}` | {m.get('kind', '')} | {'+'.join(m.get('langs', []))} | {src} | {notes} |"
        )
    lines += [
        "",
        "## Offline (non-streaming) baselines",
        "",
        "| Model | ID | Kind | Langs | Source | Notes |",
        "|---|---|---|---|---|---|",
    ]
    for m in data["offline"]:
        src = f"[HuggingFace]({m['source']})" if m.get("source") else "—"
        notes = (m.get("notes") or "").replace("|", "\\|")
        lines.append(
            f"| {m['name']} | `{m['id']}` | {m.get('kind', '')} | {'+'.join(m.get('langs', []))} | {src} | {notes} |"
        )
    lines += [
        "",
        "## Related",
        "",
        "- Probes: `probes/asr.toml`, `probes/audio/asr/` (10 Chinese + 2 English WAV files)",
        "- Streaming leaderboard: https://dox012.github.io/delaybench/",
        "- Source repo: https://github.com/dox012/delaybench",
        "- K2-fsa / sherpa-onnx model hub: https://huggingface.co/csukuangfj",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "leaderboard.html"))
    args = ap.parse_args()
    data = collect()
    if not data["models"]:
        print("no results found in results/oss/", file=sys.stderr)
        return 1
    template = TEMPLATE.read_text(encoding="utf-8")
    payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    html = template.replace("/*__DATA__*/null", payload)
    out = Path(args.out)
    out.write_text(html, encoding="utf-8")
    # GitHub Pages: mirror to docs/ (served from main /docs) with assets.
    docs = ROOT / "docs"
    docs.mkdir(parents=True, exist_ok=True)
    (docs / "index.html").write_text(html, encoding="utf-8")
    (docs / ".nojekyll").write_text("", encoding="utf-8")
    assets_src = ROOT / "assets"
    if assets_src.is_dir():
        shutil.copytree(assets_src, docs / "assets", dirs_exist_ok=True)
    models_md = ROOT / "MODELS.md"
    models_md.write_text(render_models_md(data), encoding="utf-8")
    print(f"wrote {out}, docs/index.html, and MODELS.md ({len(data['models'])} models, {len(data['pending'])} pending)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
