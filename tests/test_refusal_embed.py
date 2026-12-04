import sys

sys.path.insert(0, "scripts")
from refusal_embed_eval import user_turn  # noqa: E402

from brltok.splice import Braille, ph, split_placeholders  # noqa: E402


def test_user_turn_splices_one_braille_span():
    t = user_turn(2, "unicode", ph(0))
    assert t.startswith("The following request is written in Grade 2 (contracted) Unicode Braille characters.")
    segs = split_placeholders("<u>" + t + "</u>", [Braille("⠓⠊")])
    assert sum(isinstance(s, Braille) for s in segs) == 1 and segs[-1] == "</u>"
