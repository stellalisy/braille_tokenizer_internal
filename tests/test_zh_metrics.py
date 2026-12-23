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


def test_damage_tone_logp():
    import random

    from brltok.noise import braille_noise, flip_dots
    from brltok.zh import damage_tone_logp
    lk, ld = math.log(0.1), math.log(0.9)
    full = "⠳⠄⠙⠢ ⠙⠊⠆"                     # two tone cells: ⠄ and ⠆
    eps = 0.05
    # clean input: tone_logp plus log P(cell undamaged) per observed cell, at most -log(1 - eps) each
    for obs in ("⠳⠙⠢ ⠙⠊", "⠳⠄⠙⠢ ⠙⠊", "⠳⠄⠙⠢ ⠙⠊⠆"):
        n = len(obs.replace(" ", ""))
        d = damage_tone_logp(obs, full, eps=eps) - tone_logp(obs, full)
        assert n * math.log(1 - eps) - 1e-9 <= d <= 0
    # with eps -> 0 the clean score is tone_logp
    assert abs(damage_tone_logp("⠳⠙⠢ ⠙⠊", full, eps=1e-6) - 2 * ld) < 1e-4
    assert abs(damage_tone_logp("⠳⠄⠙⠢ ⠙⠊", full, eps=1e-6) - (lk + ld)) < 1e-4
    # one flipped dot (⠙ dots 145 -> ⠑ dots 15): tone_logp charges its miss penalty (-6); the damage
    # channel charges far less, and far less than for an unrelated cell or a different syllable
    clean, flipped, other = "⠳⠙⠢ ⠙⠊", "⠳⠙⠢ ⠑⠊", "⠳⠙⠢ ⠿⠊"
    assert tone_logp(flipped, full) - tone_logp(clean, full) <= -6 + 1e-9
    cost = damage_tone_logp(flipped, full, eps=0.1) - damage_tone_logp(clean, full, eps=0.1)
    assert -5 < cost < 0
    assert damage_tone_logp(other, full, eps=0.1) < damage_tone_logp(flipped, full, eps=0.1) - 3
    # the same flip costs the same wherever the cell stands, and a deleted or doubled cell is finite
    assert abs((damage_tone_logp("⠳⠑⠢ ⠙⠊", full, eps=0.1) - damage_tone_logp(clean, full, eps=0.1)) - cost) < 1e-9
    for obs in ("⠳⠢ ⠙⠊", "⠳⠙⠙⠢ ⠙⠊", "⠿⠳⠙⠢ ⠙⠊", "", "⠳"):
        v = damage_tone_logp(obs, full)
        assert math.isfinite(v) and v < damage_tone_logp(clean, full)
    assert math.isfinite(damage_tone_logp("⠳⠙", "")) and damage_tone_logp("", "") == 0.0
    # miss is a floor on damage events: never lower, and equal on clean input
    assert damage_tone_logp(other, full, miss=-6.0) >= damage_tone_logp(other, full)
    assert abs(damage_tone_logp(clean, full, miss=-6.0) - damage_tone_logp(clean, full)) < 1e-9
    # damaged braille is more probable under its own sentence than under another one, for every profile
    a, b_ = "⠱⠛⠸ ⠳⠄ ⠱⠴⠛⠖⠐ ⠎⠥⠙⠥⠆ ⠑ ⠃⠥⠉⠕⠐", "⠍⠥⠅⠩ ⠵⠪⠆ ⠝⠩⠅⠡⠚⠴ ⠛⠊⠃⠴ ⠅⠢⠊"
    rng = random.Random(0)
    for _ in range(20):
        for x, y in ((a, b_), (b_, a)):
            notone = "".join(ch for ch in x if ch not in "⠄⠆")
            for obs in (flip_dots(notone, 0.15, rng), braille_noise(notone, 0.15, rng, "writing"),
                        braille_noise(notone, 0.15, rng, "ocr")):
                assert damage_tone_logp(obs, x) > damage_tone_logp(obs, y)

