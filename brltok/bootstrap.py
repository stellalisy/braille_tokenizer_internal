"""Bootstrap confidence intervals: percentile intervals for a statistic over resampled items, and
paired intervals for the difference between two systems scored on the same items."""
from __future__ import annotations

import numpy as np


def _idx(n: int, reps: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n, size=(reps, n))


def ratio_ci(num, den, reps: int = 10000, seed: int = 0, alpha: float = 0.05):
    """Statistic sum(num) / sum(den) (a mean when den is all ones). Returns (value, lo, hi), percent."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    idx = _idx(len(num), reps, seed)
    boots = num[idx].sum(1) / np.maximum(den[idx].sum(1), 1e-12)
    v = num.sum() / max(den.sum(), 1e-12)
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return 100 * v, 100 * lo, 100 * hi


def paired_ratio_ci(num_a, den_a, num_b, den_b, reps: int = 10000, seed: int = 0, alpha: float = 0.05):
    """Difference A - B of ratio statistics on the same items, resampling items jointly.
    Returns (diff, lo, hi, p) in percent points; p is the two-sided bootstrap share of resamples whose
    difference has the opposite sign of the observed one (times 2, capped at 1)."""
    na, da, nb, db = (np.asarray(x, float) for x in (num_a, den_a, num_b, den_b))
    assert len(na) == len(nb)
    idx = _idx(len(na), reps, seed)
    ra = na[idx].sum(1) / np.maximum(da[idx].sum(1), 1e-12)
    rb = nb[idx].sum(1) / np.maximum(db[idx].sum(1), 1e-12)
    d = ra - rb
    obs = na.sum() / max(da.sum(), 1e-12) - nb.sum() / max(db.sum(), 1e-12)
    lo, hi = np.quantile(d, [alpha / 2, 1 - alpha / 2])
    p = min(1.0, 2 * float(np.mean(d <= 0) if obs > 0 else np.mean(d >= 0)))
    return 100 * obs, 100 * lo, 100 * hi, p


def stat_ci(items, stat, reps: int = 2000, seed: int = 0, alpha: float = 0.05):
    """Any corpus statistic stat(list_of_items) (e.g. BLEU). Returns (value, lo, hi)."""
    items = list(items)
    idx = _idx(len(items), reps, seed)
    boots = [stat([items[i] for i in row]) for row in idx]
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return stat(items), float(lo), float(hi)
