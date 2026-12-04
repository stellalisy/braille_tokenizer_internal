import math

from brltok.zh import cer, cjk_tokens, corpus_bleu, norm_zh, parse_vb, tone_logp


def test_parse_vb():
    b, z = parse_vb("⠼⠊⠑ ⠳⠄⠙⠢ ⠐⠆", "95\t有的 。\n")
    assert b == "⠳⠄⠙⠢ ⠐⠆" and z == "有的。"


def test_metrics():
    assert cjk_tokens("我们 有3个apple。") == ["我", "们", "有", "3", "个", "apple", "。"]
    assert abs(corpus_bleu(["我们有一个苹果。"], ["我们有一个苹果。"]) - 100) < 1e-9
    assert corpus_bleu(["你好"], ["再见吧了"]) == 0.0
    assert abs(cer(["我门 好"], ["我们好"]) - 100 / 3) < 1e-9
    assert norm_zh("出口, 已经 :　好") == "出口，已经：好"
    assert cer(["出口, 已经"], ["出口，已经"]) == 0.0


def test_tone_logp():
    lk, ld = math.log(0.1), math.log(0.9)
    full = "⠳⠄⠙⠢ ⠙⠊⠆"                     # two tone cells: ⠄ and ⠆
    assert abs(tone_logp("⠳⠙⠢ ⠙⠊", full) - 2 * ld) < 1e-9          # both dropped
    assert abs(tone_logp("⠳⠄⠙⠢ ⠙⠊", full) - (lk + ld)) < 1e-9       # one kept
    assert abs(tone_logp("⠳⠄⠙⠢ ⠙⠊⠆", full) - 2 * lk) < 1e-9        # both kept
    # a different syllable costs a miss; keeping a tone the candidate does not have is not free
    assert tone_logp("⠳⠙⠢ ⠙⠑", full) < tone_logp("⠳⠙⠢ ⠙⠊", full) - 5
    assert tone_logp("⠳⠙⠢ ⠙⠊⠂", "⠳⠙⠢ ⠙⠊") < -5
