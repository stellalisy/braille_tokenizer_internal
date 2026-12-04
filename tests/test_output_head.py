import torch

from brltok.output_head import BrailleHead, braille_target, joint_logits, render, split_output, to_joint
from brltok.tokenizers import RuleUnitTokenizer


class _Tok:
    """Minimal print tokenizer: one id per character."""

    def __call__(self, s, add_special_tokens=False):
        return {"input_ids": [ord(c) for c in s]}

    def decode(self, ids):
        return "".join(chr(i) for i in ids)


def _btok():
    recs = [[["⠓", "h"], ["⠑", "e"]], [["⠁", "a"]]]
    return RuleUnitTokenizer.build([[[c, t] for c, t in r] for r in recs])


def test_head_identity_init_ties_to_input_table():
    torch.manual_seed(0)
    table = torch.randn(5, 8)
    head = BrailleHead(table)
    h = torch.randn(3, 8)
    assert torch.allclose(head(h), h @ table.t(), atol=1e-5)
    lm = torch.nn.Linear(8, 11, bias=False)
    z = joint_logits(h, lm, head)
    assert z.shape == (3, 16) and torch.allclose(z[:, 11:], head(h))
    assert sum(p.numel() for p in head.parameters()) == 8 * 8 + 5   # map and bias only


def test_target_and_render_round_trip():
    tok, btok = _Tok(), _btok()
    fwd = {"he a": "⠓⠑ ⠁", "a": "⠁"}
    tgt = braille_target(["he a", "", "a"], btok, tok, 1, lambda s, g: fwd[s], end="$")
    kinds = [k for k, _ in tgt]
    assert kinds.count("t") == 3 and kinds[-1] == "t"          # two line breaks and the end mark
    n_print = 1000
    ids = to_joint(tgt, n_print)
    runs = split_output(ids, n_print)
    assert [k for k, _ in runs] == ["b", "t", "b", "t"]
    out = render(ids, n_print, tok, btok, back=lambda s, g: s.replace("⠓⠑", "he").replace("⠁", "a"))
    assert out["runs"] == ["⠓⠑ ⠁", "⠁"]
    assert out["print"] == "he a\n\na$"
    nb = sum(k == "b" for k, _ in tgt)
    assert abs(out["braille_share"] - nb / (nb + 1)) < 1e-9      # one visible print token ("$")
