"""T4 (Phase C): a word-local cell encoder that gives the frozen model one input vector per braille word.

Each braille word (cells between blanks) is read on its own: cell embeddings (a learned table plus a
linear map of the six dot bits) and in-word positions go through a small Transformer, and the first
position (a [CLS] slot) is projected to the base model's embedding width. A span of n braille words
becomes n vectors, each standing for a print word with its leading space (as E2 tokens do).

`build_t4` makes the student/teacher example for brltok.splice-style segments: braille parts hold the
list of words, and when a span's braille and print word counts match, word k's vector is paired with
the last token of print word k for the distillation loss (the same pairing as T1 to T3).

`word_targets` gives the E2-style initialization target for a print word: the mean base-model input
embedding of its tokens with a leading space. `WordCellEncoder.fit` regresses onto these before
training through the frozen model.
"""
from __future__ import annotations

import random

import torch
import torch.nn as nn

from .cells import BASE, normalize
from .splice import Braille, Example, _token_at, word_ends

N_CELL = 64
PAD, CLS, UNK = 64, 65, 66
N_SYM = 67


def cell_ids(word: str) -> list[int]:
    out = []
    for ch in word:
        m = ord(ch) - BASE
        out.append(m if 0 <= m < N_CELL else UNK)
    return out


def span_words(braille: str) -> list[str]:
    return normalize(braille).split()


class WordCellEncoder(nn.Module):
    def __init__(self, d_out: int, d: int = 512, layers: int = 3, heads: int = 8, max_cells: int = 48):
        super().__init__()
        self.config = dict(d_out=d_out, d=d, layers=layers, heads=heads, max_cells=max_cells)
        self.max_cells = max_cells
        self.cell = nn.Embedding(N_SYM, d)
        self.bits = nn.Linear(6, d, bias=False)
        self.pos = nn.Embedding(max_cells + 1, d)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, d_out)
        bits = torch.zeros(N_SYM, 6)
        for m in range(N_CELL):
            for b in range(6):
                bits[m, b] = float(m >> b & 1)
        self.register_buffer("bit_table", bits, persistent=False)

    @property
    def device(self):
        return self.out.weight.device

    def forward(self, words: list[str]) -> torch.Tensor:
        """One vector per word: [len(words), d_out] (float32)."""
        if not words:
            return torch.zeros(0, self.out.out_features, device=self.device)
        seqs = [[CLS] + cell_ids(w)[: self.max_cells] for w in words]
        T = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), T), PAD, dtype=torch.long, device=self.device)
        for i, s in enumerate(seqs):
            ids[i, : len(s)] = torch.tensor(s, device=self.device)
        pos = torch.arange(T, device=self.device).unsqueeze(0).expand_as(ids)
        x = self.cell(ids) + self.bits(self.bit_table[ids]) + self.pos(pos)
        h = self.enc(x, src_key_padding_mask=ids == PAD)
        return self.out(self.norm(h[:, 0]))

    def fit(self, words: list[str], targets: torch.Tensor, steps: int = 2000, batch: int = 512,
            lr: float = 1e-3, seed: int = 0) -> dict:
        """Regress word vectors onto targets (normalized squared error), as E3's fit does for tokens."""
        g = random.Random(seed)
        opt = torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=0.0)
        targets = targets.to(self.device).float()
        idx = list(range(len(words)))
        loss = torch.zeros(())
        for s in range(steps):
            b = g.sample(idx, min(batch, len(idx)))
            v = self([words[i] for i in b])
            t = targets[b]
            loss = ((v - t).pow(2).sum(-1) / t.pow(2).sum(-1).clamp(min=1e-6)).mean()
            for pg in opt.param_groups:
                pg["lr"] = lr * min(1.0, (s + 1) / 100) * 0.5 * (1 + torch.cos(torch.tensor(3.14159265 * s / steps)).item())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), 1.0)
            opt.step()
        return {"final_loss": round(float(loss), 4), "steps": steps, "n_words": len(words)}


def word_targets(print_words: list[str], base_tok, base_emb: torch.Tensor) -> torch.Tensor:
    """Mean base input embedding of the tokens of " " + word, per word."""
    out = torch.zeros(len(print_words), base_emb.shape[1])
    for i, w in enumerate(print_words):
        ids = base_tok(" " + w, add_special_tokens=False)["input_ids"]
        if ids:
            out[i] = base_emb[ids].float().mean(0)
    return out


def build_t4(segments: list, base_tok, target: str = "") -> Example:
    """Like brltok.splice.build, with ("b", [braille words]) parts that the encoder turns into one
    vector per word. Print text right before a braille span loses its trailing spaces."""
    ex = Example()
    teacher_str, braille_at = "", []
    for k, seg in enumerate(segments):
        if isinstance(seg, Braille):
            words = span_words(seg.braille)
            braille_at.append((len(teacher_str), seg, ex.n_prompt, len(words)))
            ex.parts.append(("b", words))
            teacher_str += seg.text
        else:
            text = seg
            if k + 1 < len(segments) and isinstance(segments[k + 1], Braille):
                text = text.rstrip(" ")
            ids = base_tok(text, add_special_tokens=False)["input_ids"] if text else []
            if ids:
                ex.parts.append(("t", ids))
            teacher_str += seg
    enc = base_tok(teacher_str, add_special_tokens=False, return_offsets_mapping=True)
    ex.teacher = enc["input_ids"]
    for start, seg, s_off, n in braille_at:
        if not seg.text:
            continue
        pends = word_ends(seg.text)
        if len(pends) != n:
            continue
        for k, pe in enumerate(pends):
            t = _token_at(enc["offset_mapping"], start + pe - 1)
            if t is not None:
                ex.pairs.append((s_off + k, t))
    if target:
        ex.target = base_tok(target, add_special_tokens=False)["input_ids"]
    return ex


def base_hash(model) -> str:
    """SHA-256 over the base model's weights, ignoring LoRA parameters and peft's name wrapping, so the
    hash of a peft-wrapped model equals the hash of the plain model it wraps."""
    import hashlib
    h = hashlib.sha256()
    items = []
    for n, p in model.named_parameters():
        if "lora_" in n:
            continue
        n = n.replace("base_model.model.", "").replace(".base_layer", "")
        items.append((n, p))
    for n, p in sorted(items, key=lambda x: x[0]):
        h.update(n.encode())
        h.update(p.detach().to("cpu").contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()
