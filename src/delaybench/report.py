"""Markdown reports for DelayBench JSON results."""

from __future__ import annotations

from typing import Any


def _ms(value: Any, digits: int = 0) -> str:
    if value is None:
        return "—"
    return f"{float(value):.{digits}f}"


def _num(value: Any, digits: int = 3) -> str:
    if value is None:
        return "—"
    return f"{float(value):.{digits}f}"


def _rate(value: Any) -> str:
    if value is None:
        return "—"
    return f"{float(value) * 100:.1f}%"


def _config_line(config: dict[str, Any]) -> str:
    if not config:
        return "—"
    return ", ".join(f"{k}={v}" for k, v in config.items() if v is not None)


def _fit_summary(fit: dict[str, Any], y_label: str, x_label: str) -> str:
    if fit.get("slope") is None or fit.get("intercept") is None:
        return "Fit unavailable (need at least two probes with different x values)."
    r2 = "—" if fit.get("r2") is None else f"{float(fit['r2']):.3f}"
    pearson = "—" if fit.get("pearson") is None else f"{float(fit['pearson']):.3f}"
    residual = "—" if fit.get("residual_stdev") is None else f"{_ms(fit['residual_stdev'])} ms"
    slope = float(fit["slope"])
    sign = "+" if slope >= 0 else "-"
    return (
        f"Fit across {fit['n']} probe means: "
        f"`{y_label} ≈ {_ms(fit['intercept'])} {sign} {abs(slope):g} × {x_label}` "
        f"(R2={r2}, Pearson r={pearson}, residual stdev={residual})."
    )


def _asr_curve_section(payload: dict[str, Any]) -> list[str]:
    curve = payload["summary"].get("duration_curve")
    if not curve:
        return []
    fit = curve["fit"]
    lines = [
        "## Latency vs audio duration",
        "",
        _fit_summary(fit, "latency_ms", "audio_s"),
        "",
        "Regression is fit on per-probe means so every probe gets equal weight; "
        "the bucket table pools all successful trials.",
        "",
        "### Duration buckets",
        "",
        "| Duration bucket | Mean audio s | Probes | Trials | P50 ms | P95 ms | Mean ms | Fit ms |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for b in curve["buckets"]:
        lat = b["latency_ms"]
        lines.append(
            f"| {b['bucket']} | {b['mean_audio_s']:.2f} | {b['probes']} | {b['n']} | "
            f"{_ms(lat['p50_ms'])} | {_ms(lat['p95_ms'])} | {_ms(lat['mean_ms'])} | "
            f"{_ms(b['fit_ms'])} |"
        )
    lines += [
        "",
        "### Curve points",
        "",
        "| Probe | Duration s | Trials | P50 ms | P95 ms | Mean ms |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for p in curve["points"]:
        lines.append(
            f"| {p['probe_id']} | {p['audio_s']:.2f} | {p['n']} | "
            f"{_ms(p['p50_ms'])} | {_ms(p['p95_ms'])} | {_ms(p['mean_ms'])} |"
        )
    lines.append("")
    return lines


def _asr_overall(payload: dict[str, Any]) -> list[str]:
    overall = payload["summary"]["overall"]
    lat = overall["latency_ms"]
    acc = overall["accuracy"]
    return [
        "## Accuracy (secondary)",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Scored trials | {acc['scored']} |",
        f"| Mean error rate | {_num(acc['mean_error_rate'])} |",
        f"| Mean CER | {_num(acc['mean_cer'])} |",
        f"| Mean WER | {_num(acc['mean_wer'])} |",
        f"| Exact match | {_rate(acc['exact_match_rate'])} |",
        "",
        "## Overall aggregate (secondary)",
        "",
        "This mean depends on the duration mix of the probe set; use the curve above "
        "when comparing providers or tracking latency.",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Trials | {overall['n']} |",
        f"| Successful | {overall['ok']} |",
        f"| Errors | {overall['errors']} |",
        f"| Latency P50 | {_ms(lat['p50_ms'])} ms |",
        f"| Latency P75 | {_ms(lat['p75_ms'])} ms |",
        f"| Latency P95 | {_ms(lat['p95_ms'])} ms |",
        f"| Latency mean | {_ms(lat['mean_ms'])} ms |",
        f"| Latency stdev | {_ms(lat['stdev_ms'])} ms |",
        "",
    ]


def _tts_overall(payload: dict[str, Any]) -> list[str]:
    overall = payload["summary"]["overall"]
    lat = overall["latency_ms"]
    first = overall["first_audio_ms"]
    lead = overall["leading_silence_ms"]
    total = overall["total_ms"]
    rtf = overall["rtf"]
    connect = overall["connect_ms"]
    return [
        "## Audible TTFA distribution",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Trials | {overall['n']} |",
        f"| Successful | {overall['ok']} |",
        f"| Errors | {overall['errors']} |",
        f"| Silent / no audible frame | {overall['silent']} |",
        f"| Audible TTFA P50 | {_ms(lat['p50_ms'])} ms |",
        f"| Audible TTFA P75 | {_ms(lat['p75_ms'])} ms |",
        f"| Audible TTFA P95 | {_ms(lat['p95_ms'])} ms |",
        f"| Audible TTFA mean | {_ms(lat['mean_ms'])} ms |",
        f"| First audio P50 | {_ms(first['p50_ms'])} ms |",
        f"| First audio P95 | {_ms(first['p95_ms'])} ms |",
        f"| Leading silence P50 | {_ms(lead['p50_ms'])} ms |",
        f"| Total stream P50 | {_ms(total['p50_ms'])} ms |",
        f"| RTF P50 | {_num(rtf['p50_ms'], 2)} |",
        f"| Connect P50 | {_ms(connect['p50_ms'])} ms |",
        "",
    ]


def _tts_curve_sections(payload: dict[str, Any]) -> list[str]:
    curve = payload["summary"].get("length_curve")
    if not curve:
        return []
    fit_ttfa = curve["fit_ttfa_ms"]
    fit_total = curve["fit_total_ms"]
    lines = [
        "## TTFA vs text length",
        "",
        _fit_summary(fit_ttfa, "TTFA_ms", "text_chars"),
        "",
        "Streaming TTS returns audio as soon as the opening is synthesized, so "
        "first-audio latency should be roughly flat with text length; compare the "
        "TTFA slope with the total-stream slope below.",
        "",
        "| Probe | Chars | Trials | TTFA P50 ms | TTFA P95 ms | First audio P50 | Leading silence P50 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for p in curve["points"]:
        lines.append(
            f"| {p['probe_id']} | {p['text_chars']} | {p['n']} | "
            f"{_ms(p['ttfa_p50_ms'])} | {_ms(p['ttfa_p95_ms'])} | "
            f"{_ms(p['first_audio_p50_ms'])} | {_ms(p['leading_silence_p50_ms'])} |"
        )
    lines += [
        "",
        "## Stream time vs text length",
        "",
        _fit_summary(fit_total, "total_ms", "text_chars"),
        "",
        "| Probe | Chars | Audio P50 ms | Total P50 ms | Total P95 ms | Fit total ms | RTF P50 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for p in curve["points"]:
        lines.append(
            f"| {p['probe_id']} | {p['text_chars']} | {_ms(p['audio_p50_ms'])} | "
            f"{_ms(p['total_p50_ms'])} | {_ms(p['total_p95_ms'])} | "
            f"{_ms(p['fit_total_ms'])} | {_num(p['rtf_p50'], 2)} |"
        )
    lines.append("")
    return lines


def _errors(payload: dict[str, Any]) -> list[str]:
    failed = [r for r in payload["records"] if not r.get("ok")]
    if not failed:
        return []
    lines = ["## Errors", "", "| Probe | Trial | Error |", "|---|---:|---|"]
    for rec in failed[:20]:
        lines.append(f"| {rec['probe_id']} | {rec['trial']} | {rec.get('error', '')} |")
    if len(failed) > 20:
        lines.append(f"\n{len(failed) - 20} more errors are in the JSON report.")
    lines.append("")
    return lines


def to_markdown(payload: dict[str, Any]) -> str:
    track = payload.get("track", "")
    meta = [
        f"# DelayBench — {track.upper()}",
        "",
        f"- Generated: {payload.get('created_at', '')}",
        f"- Provider: `{payload.get('provider', '')}`",
        f"- Config: {_config_line(payload.get('config', {}))}",
        f"- Probes: {len(payload.get('probes', []))}",
        "",
    ]
    if track == "asr":
        body = _asr_curve_section(payload) + _asr_overall(payload)
        body += [
            "Latency is measured from the start of the ASR request until the full "
            "transcript returns. Error rate is CER for CJK references and WER for "
            "space-separated languages.",
            "",
        ]
    elif track == "tts":
        body = _tts_overall(payload) + _tts_curve_sections(payload)
        body += [
            "Audible TTFA is first PCM frame arrival plus leading silence in the PCM "
            "stream, modeling playback that starts as soon as audio arrives. "
            "`warm` excludes connection setup; `cold` includes it. `Chars` counts "
            "all characters in the probe text, including punctuation.",
            "",
        ]
    else:
        body = []
    return "\n".join(meta + body + _errors(payload)).rstrip() + "\n"
