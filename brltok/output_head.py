"""Stage 3: braille tokens in the output head of a frozen print model.

The output vocabulary is the print vocabulary (the frozen model's own head) followed by the braille
vocabulary of a stage-1 input table (T3 rule units). The output vector of braille token b is tied to
its input embedding E[b] through one learned linear map M (initialized to the identity), plus a
learned per-token bias:

    logit_b(h) = h . (M E[b]) + c_b

Qwen3-1.7B ties its print input and output embeddings, and E2 rows start as means of print input
embeddings, so at initialization a braille unit scores like the print tokens it expands to. Only M
and c are trained; the model, its head and the input table stay frozen.

Joint ids: print id p stays p; braille id b becomes n_print + b.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class BrailleHead(nn.Module):
    def __init__(self, table: torch.Tensor):
        super().__init__()
        n, d = table.shape
        self.register_buffer("table", table.detach().float().clone())
        self.map = nn.Linear(d, d, bias=False)
        with torch.no_grad():
            self.map.weight.copy_(torch.eye(d))
        self.bias = nn.Parameter(torch.zeros(n))

    @property
    def n(self) -> int:
        return self.table.shape[0]

    def out_vectors(self) -> torch.Tensor:
        return self.map(self.table)                       # [n, d] = E M^T

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """Braille logits for hidden states h [..., d] (after the model's final norm)."""
        return h.float() @ self.out_vectors().t() + self.bias


def joint_logits(h: torch.Tensor, lm_head: nn.Module, head: BrailleHead) -> torch.Tensor:
    """[..., n_print + n_braille] logits: the frozen print head, then the braille head."""
    return torch.cat([lm_head(h).float(), head(h)], dim=-1)


def braille_target(lines: list, btok, base_tok, grade: int, forward, end: str = "") -> list:
    """Joint target ids for a print text written in braille line by line: each non-empty line is
    forward-translated (forward(text, grade) -> braille string) and tokenized with the braille
    tokenizer; line breaks and `end` stay print tokens. Returns [(kind, id)], kind 'b' or 't'."""
    out = []
    nl = base_tok("\n", add_special_tokens=False)["input_ids"]
    for k, line in enumerate(lines):
        if line.strip():
            out += [("b", i) for i in btok.encode(forward(line, grade))]
        if k < len(lines) - 1:
            out += [("t", i) for i in nl]
    if end:
        out += [("t", i) for i in base_tok(end, add_special_tokens=False)["input_ids"]]
    return out


def to_joint(target: list, n_print: int) -> list:
    return [i if kind == "t" else n_print + i for kind, i in target]


def split_output(ids: list, n_print: int) -> list:
    """Group joint ids into runs: [('t', [print ids]) or ('b', [braille ids])]."""
    runs = []
    for i in ids:
        kind = "b" if i >= n_print else "t"
        v = i - n_print if kind == "b" else i
        if runs and runs[-1][0] == kind:
            runs[-1][1].append(v)
        else:
            runs.append((kind, [v]))
    return runs


def render(ids: list, n_print: int, base_tok, btok, back=None, grade: int = 1) -> dict:
    """Decode joint ids. Returns the braille view (braille runs as Unicode cells, print runs as
    text), the print view (braille runs back-translated with back(braille, grade) when given),
    the braille runs, and the share of non-whitespace output tokens that are braille."""
    bview, pview, runs, nb, nt = [], [], [], 0, 0
    for kind, v in split_output(ids, n_print):
        if kind == "b":
            s = btok.decode(v)
            runs.append(s)
            bview.append(s)
            pview.append(back(s, grade) if back else s)
            nb += len(v)
        else:
            s = base_tok.decode(v)
            bview.append(s)
            pview.append(s)
            nt += sum(1 for i in v if base_tok.decode([i]).strip())
    return {"braille": "".join(bview), "print": "".join(pview), "runs": runs,
            "braille_share": nb / max(1, nb + nt)}
