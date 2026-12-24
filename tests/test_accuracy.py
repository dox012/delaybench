from delaybench.accuracy import cer, edit_distance, normalize_chars, normalize_words, score, wer


def test_normalize_chars_drops_punctuation_and_spaces():
    assert normalize_chars("你好，世界！ Hello, 2026.") == "你好世界hello2026"


def test_normalize_words_strips_punctuation():
    assert normalize_words("Today's   news, please!") == ["today", "s", "news", "please"]


def test_edit_distance():
    assert edit_distance(list("abc"), list("abc")) == 0
    assert edit_distance(list("abc"), list("ac")) == 1
    assert edit_distance(list("kitten"), list("sitting")) == 3
    assert edit_distance(["a", "b"], ["b", "a"]) == 2


def test_chinese_cer_ignores_punctuation():
    assert cer("今天星期几？", "今天星期几") == 0.0
    assert cer("今天天气怎么样", "今天天气怎样") == 1 / 7


def test_english_wer():
    assert wer("Please open the calculator.", "please open the calculator") == 0.0
    assert wer("please open the calculator", "open calculator") == 0.5


def test_score_selects_primary_unit():
    zh = score("打开计算器。", "打开计算器")
    assert zh["unit"] == "cer"
    assert zh["error_rate"] == 0.0
    assert zh["exact_match"] is True

    en = score("Please open the calculator.", "Open calculator.", language="en")
    assert en["unit"] == "wer"
    assert en["error_rate"] == 0.5
    assert en["exact_match"] is False


def test_empty_reference():
    assert cer("", "") == 0.0
    assert cer("", "anything") == 1.0
    assert wer("", "anything") == 1.0
