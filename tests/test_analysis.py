from delaybench.analysis import (
    build_asr_duration_curve,
    build_tts_length_curve,
    duration_bucket_label,
    fit_linear,
)


def test_fit_linear_perfect_line():
    fit = fit_linear([1, 2, 3], [200, 300, 400])
    assert fit["n"] == 3
    assert fit["slope"] == 100.0
    assert fit["intercept"] == 100.0
    assert fit["r2"] == 1.0
    assert fit["pearson"] == 1.0
    assert fit["residual_stdev"] == 0.0


def test_fit_linear_needs_two_points_and_x_variation():
    assert fit_linear([1], [2])["slope"] is None
    flat = fit_linear([1, 1], [2, 3])
    assert flat["slope"] is None
    assert flat["intercept"] == 2.5


def test_fit_linear_ignores_none():
    fit = fit_linear([1, None, 3], [10, 20, 30])
    assert fit["n"] == 2
    assert fit["slope"] == 10.0


def test_duration_bucket_label():
    edges = (0.0, 1.5, 3.0, 5.0)
    assert duration_bucket_label(0.6, edges) == "0-1.5s"
    assert duration_bucket_label(1.5, edges) == "1.5-3s"
    assert duration_bucket_label(2.9, edges) == "1.5-3s"
    assert duration_bucket_label(5.0, edges) == "5s+"
    assert duration_bucket_label(12.0, edges) == "5s+"


def _rec(probe_id, duration_s, latency_ms, n=1):
    return [
        {
            "probe_id": probe_id,
            "category": "x",
            "ok": True,
            "latency_ms": latency_ms + i,
            "audio_ms": duration_s * 1000.0,
        }
        for i in range(n)
    ]


def test_asr_duration_curve_fit_and_buckets():
    records = []
    records += _rec("short", 0.5, 800, n=2)
    records += _rec("medium", 2.5, 1100, n=2)
    records += _rec("long", 6.0, 1600, n=2)
    curve = build_asr_duration_curve(records)
    fit = curve["fit"]
    assert fit["n"] == 3
    assert fit["slope"] > 100
    assert fit["r2"] > 0.99
    assert [b["bucket"] for b in curve["buckets"]] == ["0-1.5s", "1.5-3s", "5s+"]
    assert all(b["probes"] == 1 for b in curve["buckets"])
    assert all(b["fit_ms"] is not None for b in curve["buckets"])
    assert [p["audio_s"] for p in curve["points"]] == [0.5, 2.5, 6.0]


def test_asr_duration_curve_empty():
    curve = build_asr_duration_curve([])
    assert curve["fit"]["slope"] is None
    assert curve["buckets"] == []
    assert curve["points"] == []


def _tts_rec(probe_id, chars, ttfa, total):
    return {
        "probe_id": probe_id,
        "category": "x",
        "ok": True,
        "text_chars": chars,
        "latency_ms": ttfa,
        "first_audio_ms": ttfa - 30,
        "leading_silence_ms": 30,
        "audio_ms": chars * 100,
        "total_ms": total,
        "rtf": total / (chars * 100),
        "audible": True,
    }


def test_tts_length_curve_flat_ttfa_growing_total():
    records = [
        _tts_rec("a", 2, 1200, 900),
        _tts_rec("b", 10, 1250, 1400),
        _tts_rec("c", 30, 1230, 2600),
    ]
    curve = build_tts_length_curve(records)
    assert [p["probe_id"] for p in curve["points"]] == ["a", "b", "c"]
    assert abs(curve["fit_ttfa_ms"]["slope"]) < 5
    assert curve["fit_total_ms"]["slope"] > 50
    assert all(p["fit_total_ms"] is not None for p in curve["points"])
