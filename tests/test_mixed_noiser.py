import random

from brltok.noise import mixed_noiser

B = "⠠⠞⠓⠑ ⠟⠥⠊⠉⠅ ⠃⠗⠕⠺⠝ ⠋⠕⠭ ⠚⠥⠍⠏⠎ ⠕⠧⠑⠗ ⠞⠓⠑ ⠇⠁⠵⠽ ⠙⠕⠛ " * 5


def test_zero_is_identity():
    assert mixed_noiser(0.0, random.Random(0))(B) == B


def test_deterministic_and_changes():
    a = mixed_noiser(0.3, random.Random(1))(B)
    b = mixed_noiser(0.3, random.Random(1))(B)
    assert a == b and a != B


def test_each_profile_keeps_word_count():
    for prof in ("flip", "writing", "ocr"):
        out = mixed_noiser(0.3, random.Random(2), profiles=(prof,))(B)
        assert len(out.split()) == len(B.split()), prof


def test_one_draw_shared_by_all_strings_of_an_example():
    rng = random.Random(3)
    f = mixed_noiser(0.3, rng, profiles=("flip",))
    state = rng.getstate()
    f(B)
    assert rng.getstate() != state   # the same rng keeps advancing; profile and rate are fixed in f
