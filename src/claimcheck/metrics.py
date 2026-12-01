"""Metric functions shared by the three evaluations (kept here so they are unit-tested)."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from typing import Any


def percentile(values: Sequence[float], p: float) -> float | None:
    """Linear-interpolated percentile (p in 0-100), as numpy's default. None for no data."""
    xs = sorted(float(v) for v in values)
    if not xs:
        return None
    if len(xs) == 1:
        return xs[0]
    k = (len(xs) - 1) * p / 100
    lo, hi = math.floor(k), math.ceil(k)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def mean(values: Iterable[float]) -> float | None:
    xs = [float(v) for v in values]
    return sum(xs) / len(xs) if xs else None


def rate(flags: Iterable[bool]) -> float | None:
    xs = list(flags)
    return sum(1 for x in xs if x) / len(xs) if xs else None


# --- NLU ------------------------------------------------------------------------------------


def slot_pairs(slots: dict[str, Any]) -> set[tuple[str, str]]:
    """Slots as comparable (name, value) pairs. Values are compared as strings so that
    2026-12-05 from YAML and "2026-12-05" from the NLU match."""
    return {(k, str(v).lower() if isinstance(v, bool) else str(v)) for k, v in slots.items() if v is not None}


def prf(tp: int, fp: int, fn: int) -> dict[str, float]:
    """Precision, recall and F1. With nothing predicted and nothing expected, all are 1.0."""
    precision = tp / (tp + fp) if tp + fp else 1.0
    recall = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def slot_scores(gold: list[dict[str, Any]], predicted: list[dict[str, Any]]) -> dict[str, float]:
    """Micro-averaged slot precision/recall/F1 over (slot, value) pairs."""
    tp = fp = fn = 0
    for g, p in zip(gold, predicted, strict=True):
        gs, ps = slot_pairs(g), slot_pairs(p)
        tp += len(gs & ps)
        fp += len(ps - gs)
        fn += len(gs - ps)
    return {**prf(tp, fp, fn), "tp": tp, "fp": fp, "fn": fn}


def set_scores(gold: list[Iterable[str]], predicted: list[Iterable[str]]) -> dict[str, float]:
    """Micro precision/recall/F1 for sets of ids (e.g. documents reported)."""
    tp = fp = fn = 0
    for g, p in zip(gold, predicted, strict=True):
        gs, ps = set(g), set(p)
        tp += len(gs & ps)
        fp += len(ps - gs)
        fn += len(gs - ps)
    return prf(tp, fp, fn)


# --- Retrieval ------------------------------------------------------------------------------


def recall_at_k(relevant: set[str], ranked: Sequence[str], k: int) -> float:
    """1.0 if any relevant clause is in the top k (one correct clause is enough to answer)."""
    return 1.0 if relevant & set(ranked[:k]) else 0.0


def reciprocal_rank(relevant: set[str], ranked: Sequence[str]) -> float:
    for i, item in enumerate(ranked, start=1):
        if item in relevant:
            return 1.0 / i
    return 0.0
