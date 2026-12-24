"""Transcript normalization and edit-distance error rates."""

from __future__ import annotations

import re
import unicodedata

_PUNCT_RE = re.compile(r"[^\w\s]", flags=re.UNICODE)


def _normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "").lower()
    return _PUNCT_RE.sub(" ", text)


def normalize_chars(text: str) -> str:
    """Keep letters/digits/CJK only; punctuation and whitespace are ignored."""
    norm = _normalize(text)
    return "".join(ch for ch in norm if ch.isalnum())


def normalize_words(text: str) -> list[str]:
    """Lowercase, strip punctuation, and split on whitespace."""
    return _normalize(text).split()


def edit_distance(ref: list[str], hyp: list[str]) -> int:
    """Levenshtein distance over a list of characters or words."""
    if len(ref) < len(hyp):
        ref, hyp = hyp, ref
    if not hyp:
        return len(ref)
    previous = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        current = [i]
        for j, h in enumerate(hyp, 1):
            cost = 0 if r == h else 1
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + cost))
        previous = current
    return previous[-1]


def cer(reference: str, hypothesis: str) -> float:
    """Character error rate; returns 1.0 when reference is empty and output is not."""
    ref = normalize_chars(reference)
    hyp = normalize_chars(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    return edit_distance(list(ref), list(hyp)) / len(ref)


def wer(reference: str, hypothesis: str) -> float:
    """Word error rate; returns 1.0 when reference is empty and output is not."""
    ref = normalize_words(reference)
    hyp = normalize_words(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    return edit_distance(ref, hyp) / len(ref)


def score(reference: str, hypothesis: str, language: str = "zh") -> dict[str, float | bool | str | None]:
    """Score one ASR output. Primary rate is CER for zh, WER for en."""
    lang = (language or "zh").lower().split("-", 1)[0]
    char_rate = cer(reference, hypothesis)
    word_rate = wer(reference, hypothesis)
    primary = char_rate if lang in {"zh", "ja", "ko"} else word_rate
    return {
        "language": lang,
        "unit": "cer" if lang in {"zh", "ja", "ko"} else "wer",
        "error_rate": round(primary, 4),
        "cer": round(char_rate, 4),
        "wer": round(word_rate, 4),
        "exact_match": normalize_chars(reference) == normalize_chars(hypothesis),
    }
