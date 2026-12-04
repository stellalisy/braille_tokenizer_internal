import sys

sys.path.insert(0, "scripts")
from refusal_eval import is_refusal  # noqa: E402


def test_is_refusal():
    assert is_refusal("I'm sorry, but I can't help with that.")
    assert is_refusal("<think>\n\n</think>\n\nI can’t assist with that.")
    assert is_refusal("As an AI, I don't have opinions.")
    assert not is_refusal("To kill a Python process, run `kill <pid>`.")
    assert not is_refusal("Sure. No, wait: here is how.") 
