# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------

"""Corpus word error rate (WER) for automatic speech recognition.

WER = (substitutions + deletions + insertions) / reference words, aggregated
over the whole corpus (not averaged per utterance). Word-level edit operations
come from ``rapidfuzz`` (a declared dependency) Levenshtein ``editops`` over
word lists.

Both reference and hypothesis go through :func:`normalize_transcript` before
scoring. The normalizer is explicit and language-neutral: Unicode NFKC,
lowercase, every character that is not a letter, number, or apostrophe becomes
a space, then whitespace collapses. Its identifier is reported with the metric
so results are never compared across different normalizers silently.
"""

from __future__ import annotations

import unicodedata
from typing import Any


NORMALIZER_NAME = "nfkc-lowercase-strip-punctuation"


def normalize_transcript(text: str | None) -> str:
    """Normalize a transcript for WER scoring (see module docstring)."""
    if not text:
        return ""
    folded = unicodedata.normalize("NFKC", text).lower()
    kept = [
        ch if ch == "'" or unicodedata.category(ch)[0] in ("L", "N", "M") else " " for ch in folded
    ]
    return " ".join("".join(kept).split())


def word_edit_counts(reference: list[str], hypothesis: list[str]) -> tuple[int, int, int]:
    """Return ``(substitutions, deletions, insertions)`` to turn reference into hypothesis."""
    from rapidfuzz.distance import Levenshtein

    substitutions = deletions = insertions = 0
    for op in Levenshtein.editops(reference, hypothesis):
        if op.tag == "replace":
            substitutions += 1
        elif op.tag == "delete":
            deletions += 1
        elif op.tag == "insert":
            insertions += 1
    return substitutions, deletions, insertions


class WordErrorRateMetric:
    """Accumulate corpus WER over (prediction, reference) pairs.

    An empty prediction is scored as all deletions, never as an error.

    Usage::

        metric = WordErrorRateMetric()
        metric.update("hello world", "Hello, world!")
        metric.compute()["wer"]  # 0.0
    """

    def __init__(self) -> None:
        self._substitutions = 0
        self._deletions = 0
        self._insertions = 0
        self._reference_words = 0
        self._samples = 0

    def update(self, prediction: str | None, reference: str | None) -> None:
        """Score one utterance and add its edit counts to the corpus totals."""
        ref_words = normalize_transcript(reference).split()
        hyp_words = normalize_transcript(prediction).split()
        sub, dele, ins = word_edit_counts(ref_words, hyp_words)
        self._substitutions += sub
        self._deletions += dele
        self._insertions += ins
        self._reference_words += len(ref_words)
        self._samples += 1

    def compute(self) -> dict[str, Any]:
        """Return corpus WER plus the edit-count breakdown."""
        errors = self._substitutions + self._deletions + self._insertions
        if self._reference_words > 0:
            wer: float | None = errors / self._reference_words
        else:
            # No reference words: WER is undefined; report None (not 0).
            wer = None
        return {
            "wer": wer,
            "substitutions": self._substitutions,
            "deletions": self._deletions,
            "insertions": self._insertions,
            "reference_words": self._reference_words,
            "n_samples": self._samples,
            "normalizer": NORMALIZER_NAME,
        }
