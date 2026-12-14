import numpy as np
import pytest

from brltok.nc_qgate import (balanced_accuracy, fit_logistic, fit_threshold, item_signals, logistic_score,
                             predict_threshold, route, seq_mismatch)


def test_seq_mismatch():
    assert seq_mismatch([], []) == 0.0
    assert seq_mismatch(["a", "b"], ["a", "b"]) == 0.0
    assert seq_mismatch(["a", "b", "c", "d"], ["a", "x", "c", "d"]) == 0.25
    assert seq_mismatch(["a", "b", "c"], ["a", "c"]) == pytest.approx(1 / 3)   # one word lost, two aligned
    assert seq_mismatch(["a"], []) == 1.0


def test_item_signals():
    spans = ["⠁⠃ ⠉", "⠙"]
    s = item_signals(spans, [-6.0, -4.0], back=["ab c", "d"], roundtrip=["⠁⠃ ⠉", "⠙"], reader=["ab c", "d"])
    assert s["lm"] == pytest.approx(-10.0 / 7)      # 4 symbols + boundary, 1 symbol + boundary
    assert s["rt"] == 0.0 and s["dis"] == 0.0 and s["n_cells"] == 4 and s["n_words"] == 3
    s = item_signals(spans, [-6.0, -4.0], back=["ab c", "d"], roundtrip=["⠁⠃ ⠑", "⠙"], reader=["ab x", "q"])
    assert s["rt"] == pytest.approx(1 / 3) and s["dis"] == pytest.approx(2 / 3)


def test_fit_threshold_separable_both_directions():
    v = np.array([0.0, 0.1, 0.2, 1.0, 1.1, 1.2])
    y = np.array([0, 0, 0, 1, 1, 1], bool)
    t, s, acc = fit_threshold(v, y)
    assert (s, acc) == (1, 1.0) and t == pytest.approx(0.6)
    assert (predict_threshold(v, t, s) == y).all()
    t, s, acc = fit_threshold(-v, y)
    assert (s, acc) == (-1, 1.0) and t == pytest.approx(-0.6)
    assert (predict_threshold(-v, t, s) == y).all()


def test_fit_threshold_matches_brute_force():
    rng = np.random.default_rng(0)
    y = rng.random(300) < 0.3
    v = np.round(rng.normal(size=300) + 1.2 * y, 1)       # rounded, so there are tied values
    t, s, acc = fit_threshold(v, y)
    u = np.unique(v)
    cands = np.concatenate([[u[0] - 1], (u[:-1] + u[1:]) / 2, [u[-1] + 1]])
    brute = max(balanced_accuracy(sg * v > sg * c, y) for c in cands for sg in (1, -1))
    assert acc == pytest.approx(brute)
    assert balanced_accuracy(predict_threshold(v, t, s), y) == pytest.approx(acc)


def test_fit_threshold_needs_both_classes():
    with pytest.raises(AssertionError):
        fit_threshold([0.0, 1.0], [True, True])


def test_logistic_separates_and_is_deterministic():
    rng = np.random.default_rng(1)
    y = rng.random(400) < 0.2
    X = np.c_[rng.normal(size=400) + 3 * y, rng.normal(size=400) - 3 * y, np.zeros(400)]   # third column constant
    m = fit_logistic(X, y)
    assert m == fit_logistic(X, y)
    sc = logistic_score(m, X)
    assert balanced_accuracy(sc > 0, y) > 0.95
    assert m["w"][0] > 0 > m["w"][1] and m["w"][2] == pytest.approx(0.0)


def test_route():
    out = route([True, False, True], rules_score=[1, 1, 0], decoder_score=[0, 0, 1])
    assert out.tolist() == [0.0, 1.0, 1.0]


def test_apply_gate_single_signal_and_logistic():
    from brltok.nc_qgate import apply_gate
    X = np.array([[-1.0, 0.0, 0.0], [-2.0, 0.1, 0.05], [-3.0, 0.0, 0.3]])
    fit = {"chosen": "dis", "detectors": {"dis": {"threshold": 0.01, "sign": 1}}}
    assert apply_gate(fit, X).tolist() == [False, True, True]
    fit = {"chosen": "lm", "detectors": {"lm": {"threshold": -2.5, "sign": -1}}}
    assert apply_gate(fit, X).tolist() == [False, False, True]
    lg = {"mean": [0.0, 0.0, 0.0], "std": [1.0, 1.0, 1.0], "w": [0.0, 10.0, 10.0], "b": -1.0}
    fit = {"chosen": "all", "detectors": {"all": {"threshold": 0.0, "sign": 1, "logistic": lg}}}
    assert apply_gate(fit, X).tolist() == [False, True, True]     # scores -1, 0.5, 2
