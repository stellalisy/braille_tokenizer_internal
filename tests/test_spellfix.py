from collections import Counter

from brltok.spellfix import SpellFixer, _case_like


def test_spellfix_basic():
    fx = SpellFixer(Counter({"the": 100, "hello": 10, "world": 10, "a": 50, "bank": 5}))
    assert fx("Helo wrld, the 36 e\u2032; bnak!") == "Hello world, the 36 e\u2032; bank!"
    assert fx("A) bank") == "A) bank"
    assert fx("zzzzzzzz") == "zzzzzzzz"          # nothing within distance 2: kept
    assert fx("x\\456/y 1,000") == "x\\456/y 1,000"     # short tokens, escapes, numbers kept
    assert _case_like("HELO", "hello") == "HELLO" and _case_like("Helo", "hello") == "Hello"
