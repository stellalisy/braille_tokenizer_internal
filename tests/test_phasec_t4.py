import torch

from brltok.phasec_t4 import WordCellEncoder, base_hash, build_t4, cell_ids, span_words, word_targets
from brltok.splice import Braille


class Tok:
    """Whitespace tokenizer with character offsets, enough for build_t4."""
    def __init__(self):
        self.vocab = {}

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        ids, offs, i = [], [], 0
        for w in text.split(" "):
            if w:
                ids.append(self.vocab.setdefault(w, len(self.vocab)))
                offs.append((i, i + len(w)))
            i += len(w) + 1
        out = {"input_ids": ids}
        if return_offsets_mapping:
            out["offset_mapping"] = offs
        return out


def test_encoder_shapes_and_fit():
    torch.manual_seed(0)
    enc = WordCellEncoder(16, d=32, layers=1, heads=4)
    words = ["⠓⠑", "⠁", "⠃⠗⠇x"]
    assert cell_ids("⠃⠗⠇x")[-1] == 66
    v = enc(words)
    assert v.shape == (3, 16) and torch.isfinite(v).all()
    assert enc([]).shape == (0, 16)
    tgt = torch.randn(3, 16)
    before = ((enc(words) - tgt).pow(2).sum(-1) / tgt.pow(2).sum(-1)).mean().item()
    r = enc.fit(words, tgt, steps=200, batch=3, lr=3e-3)
    assert r["final_loss"] < before


def test_build_t4_pairs_words_with_print_words():
    tok = Tok()
    ex = build_t4(["Braille: ", Braille("⠓⠑⠀⠁", "he a"), " Print:"], tok, " he a")
    assert [k for k, _ in ex.parts] == ["t", "b", "t"]
    assert ex.parts[1][1] == ["⠓⠑", "⠁"] and span_words("⠓⠑⠀⠁") == ["⠓⠑", "⠁"]
    assert ex.n_prompt == 1 + 2 + 1
    assert [s for s, _ in ex.pairs] == [1, 2]
    teacher_words = [w for w in "Braille: he a Print:".split(" ") if w]
    inv = {v: k for k, v in tok.vocab.items()}
    assert [inv[ex.teacher[t]] for _, t in ex.pairs] == ["he", "a"]
    ex2 = build_t4(["x ", Braille("⠓⠑⠀⠁", "he")], tok)
    assert ex2.pairs == []


def test_word_targets_and_hash():
    tok = Tok()
    tok("a b")
    emb = torch.arange(8, dtype=torch.float32).view(4, 2)
    t = word_targets(["a", "b"], tok, emb)
    assert torch.equal(t[0], emb[0]) and torch.equal(t[1], emb[1])
    m = torch.nn.Linear(2, 2)
    h = base_hash(m)
    assert h == base_hash(m)
    with torch.no_grad():
        m.weight[0, 0] += 1
    assert h != base_hash(m)
