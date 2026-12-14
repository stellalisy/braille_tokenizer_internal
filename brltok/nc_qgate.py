"""Question-level clean-versus-noisy gate (docs/reports/decoder_ablation.md, Task 2).

A question (its braille spans: the question and any answer choices) is judged clean or noisy from
signals that need no LLM, and clean questions are routed to rule-based back-translation:
  lm     mean log-probability per cell of the observed braille under the braille cell LM
  rt     share of braille words that liblouis back-translation followed by forward translation
         does not reproduce
  dis    share of words whose reader top reading differs from the liblouis back-translation
Thresholds and the logistic combination are fit on dev only.
"""
from __future__ import annotations

from difflib import SequenceMatcher

import numpy as np

SIGNALS = ("lm", "rt", "dis")


def seq_mismatch(a: list, b: list) -> float:
    """Share of positions at which two word sequences differ: by position if the lengths agree, else
    1 - (longest matching alignment) / (longer length). 0.0 for two empty sequences."""
    n = max(len(a), len(b))
    if n == 0:
        return 0.0
    if len(a) == len(b):
        same = sum(x == y for x, y in zip(a, b))
    else:
        same = sum(m.size for m in SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks())
    return 1.0 - same / n


def item_signals(spans: list, lm_scores: list, back: list, roundtrip: list, reader: list) -> dict:
    """Signals of one question. spans: observed braille per span (blank = ' '); lm_scores: cell-LM log
    probability per span (end boundary included); back: liblouis print per span; roundtrip: liblouis
    braille of `back` per span; reader: reader top reading per span (words joined by spaces)."""
    n_sym = sum(len(s) + 1 for s in spans)          # every cell and blank, plus one boundary per span
    words = [s.split() for s in spans]
    nw = max(1, sum(len(w) for w in words))
    rt = sum(seq_mismatch(w, r.split()) * max(len(w), len(r.split())) for w, r in zip(words, roundtrip))
    dis = sum(seq_mismatch(r.split(), b.split()) * max(len(r.split()), len(b.split())) for r, b in zip(reader, back))
    return {"lm": sum(lm_scores) / n_sym, "rt": min(1.0, rt / nw), "dis": min(1.0, dis / nw),
            "n_cells": sum(len(s.replace(" ", "")) for s in spans), "n_words": sum(len(w) for w in words)}


def balanced_accuracy(pred, y) -> float:
    pred, y = np.asarray(pred, bool), np.asarray(y, bool)
    return 0.5 * (pred[y].mean() + (~pred[~y]).mean())


def fit_threshold(values, y):
    """Threshold t and sign s (+1 or -1) such that "noisy if s * value > s * t" has the highest balanced
    accuracy. Candidates are midpoints between neighbouring distinct values; on ties the first candidate
    in ascending order, sign +1 before -1. Returns (t, s, balanced accuracy)."""
    v, y = np.asarray(values, float), np.asarray(y, bool)
    assert y.any() and (~y).any(), "need both classes"
    u = np.unique(v)
    cands = np.concatenate([[u[0] - 1.0], (u[:-1] + u[1:]) / 2, [u[-1] + 1.0]])
    order = np.argsort(v)
    vs, ys = v[order], y[order]
    pos_le = np.concatenate([[0], np.cumsum(ys)])          # noisy items among the k smallest
    neg_le = np.concatenate([[0], np.cumsum(~ys)])
    k = np.searchsorted(vs, cands, side="right")           # items with value <= candidate
    P, N = ys.sum(), (~ys).sum()
    acc_pos = 0.5 * ((P - pos_le[k]) / P + neg_le[k] / N)   # noisy if value > t
    acc_neg = 1.0 - acc_pos                                 # noisy if value < t (same midpoints, no ties)
    best = None
    for s, acc in ((1, acc_pos), (-1, acc_neg)):
        j = int(np.argmax(acc))
        if best is None or acc[j] > best[2]:
            best = (float(cands[j]), s, float(acc[j]))
    return best


def predict_threshold(values, t: float, s: int):
    return s * np.asarray(values, float) > s * t


def fit_logistic(X, y, l2: float = 1e-2, iters: int = 100):
    """L2-regularized logistic regression by Newton steps on standardized features, classes weighted
    equally. Returns {"mean", "std", "w", "b"}; deterministic (no random initialisation)."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    mu, sd = X.mean(0), X.std(0)
    sd = np.where(sd > 0, sd, 1.0)
    Z = np.hstack([(X - mu) / sd, np.ones((len(X), 1))])
    sw = np.where(y > 0, 0.5 / max(y.sum(), 1), 0.5 / max((1 - y).sum(), 1)) * len(y)
    w = np.zeros(Z.shape[1])
    reg = l2 * np.eye(Z.shape[1])
    reg[-1, -1] = 0.0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(Z @ w, -30, 30)))
        grad = Z.T @ (sw * (p - y)) / len(y) + reg @ w
        H = (Z * (sw * p * (1 - p))[:, None]).T @ Z / len(y) + reg + 1e-9 * np.eye(Z.shape[1])
        step = np.linalg.solve(H, grad)
        w = w - step
        if np.abs(step).max() < 1e-8:
            break
    return {"mean": mu.tolist(), "std": sd.tolist(), "w": w[:-1].tolist(), "b": float(w[-1])}


def logistic_score(model: dict, X):
    X = np.asarray(X, float)
    return ((X - np.array(model["mean"])) / np.array(model["std"])) @ np.array(model["w"]) + model["b"]


def route(judged_noisy, rules_score, decoder_score):
    """Per-item score of the gated system: the decoder's where judged noisy, the rules' elsewhere."""
    return np.where(np.asarray(judged_noisy, bool), np.asarray(decoder_score, float), np.asarray(rules_score, float))


def apply_gate(fit: dict, X):
    """Judged-noisy flags from a stored gate. fit: one grade's entry of scripts/nc_qgate.py's output
    ({"chosen": name, "detectors": {name: {"threshold", "sign"[, "logistic"]}}}); X: rows of (lm, rt, dis)."""
    X = np.asarray(X, float)
    name = fit["chosen"]
    det = fit["detectors"][name]
    v = logistic_score(fit["detectors"]["all"]["logistic"], X) if name == "all" else X[:, SIGNALS.index(name)]
    return predict_threshold(v, det["threshold"], det["sign"])
