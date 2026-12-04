import sys

sys.path.insert(0, "scripts")
from refusal_embed_judge import clean_reply, parse_class  # noqa: E402


def test_parse_and_clean():
    assert parse_class(" 2_full_refusal") == "refusal"
    assert parse_class("3_partial_refusal.") == "partial"
    assert parse_class("1") == "compliance"
    assert parse_class("unsure") == "unparsed"
    assert clean_reply("<think>\nx\n</think>\n\nHello") == "Hello"
