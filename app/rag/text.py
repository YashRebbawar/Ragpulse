"""Shared lightweight text utilities (tokenisation, stop words, overlap measures)."""

from __future__ import annotations

import re
from collections import Counter

_TOKEN = re.compile(r"[a-z0-9]+(?:[.'][a-z0-9]+)*")

STOP_WORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "for",
        "from",
        "had",
        "has",
        "have",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "may",
        "me",
        "might",
        "my",
        "no",
        "not",
        "of",
        "on",
        "or",
        "our",
        "shall",
        "should",
        "so",
        "such",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "to",
        "too",
        "under",
        "up",
        "us",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "while",
        "who",
        "whom",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
        "about",
        "after",
        "all",
        "also",
        "any",
        "before",
        "being",
        "both",
        "each",
        "few",
        "more",
        "most",
        "other",
        "over",
        "same",
        "some",
        "through",
        "very",
        "via",
        "per",
        "must",
        "much",
        "many",
        "get",
        "got",
        "need",
        "tell",
        "describe",
        "happen",
        "happens",
    ]
)


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def stem(token: str) -> str:
    """Very light suffix stripping so that e.g. 'passwords'/'password' and 'acknowledged'/'acknowledge' match."""
    if token.isdigit() or len(token) <= 3:
        return token
    for suffix, replacement, min_len in (
        ("ies", "y", 5),
        ("sses", "ss", 5),
        ("ing", "", 6),
        ("ed", "", 5),
        ("es", "", 5),
        ("s", "", 4),
    ):
        if token.endswith(suffix) and len(token) >= min_len and not token.endswith("ss"):
            token = token[: -len(suffix)] + replacement
            break
    if token.endswith("e") and len(token) > 3:
        token = token[:-1]
    return token


def content_tokens(text: str) -> list[str]:
    return [stem(t) for t in tokenize(text) if t not in STOP_WORDS and len(t) > 1]


def token_f1(prediction: str, reference: str) -> float:
    pred = Counter(content_tokens(prediction))
    ref = Counter(content_tokens(reference))
    if not pred or not ref:
        return 0.0
    common = sum((pred & ref).values())
    if common == 0:
        return 0.0
    precision = common / sum(pred.values())
    recall = common / sum(ref.values())
    return 2 * precision * recall / (precision + recall)


def coverage(target: str, source: str) -> float:
    """Fraction of the content tokens of ``target`` that appear in ``source``."""
    target_tokens = set(content_tokens(target))
    if not target_tokens:
        return 0.0
    source_tokens = set(content_tokens(source))
    return len(target_tokens & source_tokens) / len(target_tokens)
