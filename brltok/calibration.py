"""Calibration of word-level confidences: expected calibration error and temperature scaling."""
from __future__ import annotations

import math

import numpy as np


def softmax(scores, temp: float = 1.0) -> np.ndarray:
    x = np.asarray(scores, dtype=float) / temp
    x = x - x.max()
    e = np.exp(x)
    return e / e.sum()


def ece(conf, correct, bins: int = 15):
    """Expected calibration error (percent) with equal-width bins, and the per-bin table
    [(lo, hi, n, mean confidence, accuracy)]."""
    conf = np.asarray(conf, dtype=float)
    correct = np.asarray(correct, dtype=float)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1], right=True), 0, bins - 1)
    tot, table = 0.0, []
    for b in range(bins):
        m = idx == b
        if not m.any():
            continue
        c, a = conf[m].mean(), correct[m].mean()
        tot += m.sum() * abs(c - a)
        table.append((float(edges[b]), float(edges[b + 1]), int(m.sum()), round(float(c), 4), round(float(a), 4)))
    return 100 * tot / max(1, len(conf)), table


def fit_temperature(score_lists, gold, grid=None) -> float:
    """Temperature minimizing the negative log likelihood of the gold candidate (items with gold < 0,
    i.e. gold not among the candidates, are skipped)."""
    grid = grid if grid is not None else np.exp(np.linspace(math.log(0.05), math.log(20), 121))
    pairs = [(np.asarray(s, dtype=float), g) for s, g in zip(score_lists, gold) if g >= 0 and len(s) > 1]
    best, best_t = math.inf, 1.0
    for t in grid:
        nll = -sum(math.log(max(softmax(s, t)[g], 1e-300)) for s, g in pairs)
        if nll < best:
            best, best_t = nll, float(t)
    return best_t
