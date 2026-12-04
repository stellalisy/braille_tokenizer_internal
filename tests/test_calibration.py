import numpy as np

from brltok.calibration import ece, fit_temperature, softmax


def test_ece_perfect_and_overconfident():
    rng = np.random.default_rng(0)
    conf = rng.uniform(0, 1, 20000)
    correct = rng.uniform(0, 1, 20000) < conf
    e, table = ece(conf, correct)
    assert e < 1.5 and sum(t[2] for t in table) == 20000
    e2, _ = ece(np.ones(100), np.zeros(100))
    assert abs(e2 - 100) < 1e-9


def test_fit_temperature_recovers_scale():
    rng = np.random.default_rng(1)
    scores, gold = [], []
    for _ in range(3000):
        s = rng.normal(0, 2, 5)
        p = softmax(s)                      # true model: temperature 1 on s
        gold.append(int(rng.choice(5, p=p)))
        scores.append(3.0 * s)              # overconfident by a factor 3
    t = fit_temperature(scores, gold)
    assert 2.4 < t < 3.7
    assert abs(softmax([0.0, 0.0]).sum() - 1) < 1e-12
