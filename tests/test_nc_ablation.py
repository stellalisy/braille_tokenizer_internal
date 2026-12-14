import pytest

from brltok.nc_ablation import PRIOR, readings, select_config, variant_setting
from brltok.nc_decode import Cand, Word

LIKS = {"reader": (None, 1.0, 0.0, 0.0), "chain-mix0.1": ("mix0.1", 0.0, 0.0, 1.0),
        "chain-mix0.2+reader2.0": ("mix0.2", 2.0, 0.0, 1.0), "chain-matched": ("matched", 0.0, 0.0, 1.0)}


def _dev():
    def row(acc, s=1.0, br=0.0, llm=0.0):
        return {"tune_mean": acc, "weights": {"s": s, "br": br, "llm": llm}}
    return {"table": {"reader|none": row(83.0), "chain-mix0.1|none": row(64.0), "chain-mix0.2+reader2.0|none": row(79.0),
                      "chain-matched|none": row(99.0),
                      "reader|braille": row(85.0, 1.0, 0.5), "chain-mix0.1|braille": row(92.0, 0.5, 0.5),
                      "chain-mix0.2+reader2.0|braille": row(92.0, 2.0, 1.0), "chain-matched|braille": row(99.0, 1.0, 1.0),
                      "reader|llm": row(95.0, 1.0, 0.0, 1.0), "chain-mix0.1|llm": row(93.0, 0.5, 0.0, 1.0)}}


def test_select_matches_nc_dev_without_restriction():
    assert select_config(_dev(), "none", LIKS, need_chain=False) == "reader|none"
    assert select_config(_dev(), "llm", LIKS, need_chain=False) == "reader|llm"


def test_select_needs_channel_and_skips_matched():
    assert select_config(_dev(), "none", LIKS) == "chain-mix0.2+reader2.0|none"
    assert select_config(_dev(), "llm", LIKS) == "chain-mix0.1|llm"


def test_select_first_row_on_ties():
    assert select_config(_dev(), "braille", LIKS) == "chain-mix0.1|braille"


def test_select_unknown_prior():
    with pytest.raises(ValueError):
        select_config(_dev(), "both", LIKS)


def test_variant_setting_weights():
    cfg, w, eps = variant_setting(_dev(), "b", LIKS)
    assert cfg == "chain-mix0.2+reader2.0|none" and eps == 0.2
    assert (w.r, w.p, w.ch, w.br, w.llm) == (2.0, 0.0, 1.0, 0.0, 0.0)
    cfg, w, eps = variant_setting(_dev(), "c", LIKS)
    assert eps == 0.1 and (w.r, w.ch, w.br, w.llm) == (0.0, 0.5, 0.5, 0.0)
    cfg, w, eps = variant_setting(_dev(), "d", LIKS)
    assert (w.ch, w.br, w.llm) == (0.5, 0.0, 1.0)
    assert PRIOR["e"] == "both"


def test_readings():
    item = [[Word("x", [Cand("a", 0.0), Cand("b", -1.0)]), Word("y", [Cand("c", 0.0)])], [Word("z", [Cand("d", 0.0), Cand("e", -1.0)])]]
    assert readings(item, [[1, 0], [0]]) == ["b c", "d"]
    assert readings(item, [[0, 0], [1]]) == ["a c", "e"]
