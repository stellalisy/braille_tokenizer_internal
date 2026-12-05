import numpy as np

from brltok.bootstrap import paired_ratio_ci, ratio_ci, stat_ci


def test_ratio_ci_brackets_mean():
    rng = np.random.default_rng(0)
    x = (rng.uniform(size=2000) < 0.6).astype(float)
    v, lo, hi = ratio_ci(x, np.ones_like(x), reps=2000)
    assert lo < v < hi and abs(v - 100 * x.mean()) < 1e-9
    assert 2 < hi - lo < 6          # about +-2.1 points for n=2000, p=0.6


def test_paired_detects_real_difference_and_not_noise():
    rng = np.random.default_rng(1)
    a = (rng.uniform(size=1500) < 0.6).astype(float)
    b = a.copy()
    flip = rng.choice(1500, 120, replace=False)
    b[flip] = 0                                   # b strictly worse on 120 items
    d, lo, hi, p = paired_ratio_ci(a, np.ones(1500), b, np.ones(1500), reps=2000)
    assert d > 0 and lo > 0 and p < 0.01
    d, lo, hi, p = paired_ratio_ci(a, np.ones(1500), a, np.ones(1500), reps=500)
    assert d == 0 and lo == 0 and hi == 0


def test_stat_ci_generic():
    v, lo, hi = stat_ci(list(range(100)), lambda xs: float(np.mean(xs)), reps=300)
    assert lo < v < hi
