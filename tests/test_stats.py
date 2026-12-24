from delaybench.stats import mean_or_none, percentile, summarize


def test_percentile_known_values():
    values = [10, 20, 30, 40]
    assert percentile(values, 0.0) == 10
    assert percentile(values, 0.5) == 25
    assert percentile(values, 0.95) == 38.5
    assert percentile(values, 1.0) == 40


def test_percentile_empty_and_single():
    assert percentile([], 0.5) is None
    assert percentile([7.5], 0.95) == 7.5


def test_summarize_empty():
    s = summarize([])
    assert s["n"] == 0
    assert s["p95_ms"] is None
    assert s["mean_ms"] is None


def test_summarize_ignores_none_and_rounds():
    s = summarize([100, None, 200, 300])
    assert s["n"] == 3
    assert s["mean_ms"] == 200.0
    assert s["median_ms"] == 200.0
    assert s["p95_ms"] == 290.0
    assert s["min_ms"] == 100.0
    assert s["max_ms"] == 300.0
    assert s["stdev_ms"] == 100.0


def test_single_value_has_zero_stdev():
    s = summarize([123.456])
    assert s["n"] == 1
    assert s["stdev_ms"] == 0.0
    assert s["p95_ms"] == 123.46


def test_mean_or_none():
    assert mean_or_none([]) is None
    assert mean_or_none([1, None, 2]) == 1.5
