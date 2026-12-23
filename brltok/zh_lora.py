"""Helpers for the plain LoRA baseline of the Chinese track (scripts/zh_lora.py)."""
from __future__ import annotations

import re

from .cells import normalize, to_ascii

FORMATS = ("unicode", "ascii")
USER = "把下面的中文盲文转写成汉字，只输出汉字。\n\n{braille}"


def format_braille(braille: str, fmt: str) -> str:
    """The braille sentence as the model sees it: Unicode cells with word spaces, or Braille ASCII
    (one character per cell, brltok.cells.to_ascii)."""
    if fmt == "unicode":
        return braille
    if fmt == "ascii":
        return to_ascii(normalize(braille))
    raise ValueError(fmt)


def user_turn(braille: str, fmt: str) -> str:
    return USER.format(braille=format_braille(braille, fmt))


def clean_hyp(text: str) -> str:
    """Model reply -> hypothesis: drop a thinking block and keep the first non-empty line."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    for line in text.splitlines():
        if line.strip():
            return line.strip()
    return ""


def step_indices(n: int, batch: int, seed: int, step: int) -> list[int]:
    """Training examples of one step, a function of (seed, step) only, so a resumed run draws the
    same batches."""
    import random
    return random.Random(seed * 1_000_003 + step).sample(range(n), batch)


TONES = "⠁⠂⠄⠆"


def restore_spaces(full: str, spaced: str) -> str | None:
    """Put the word spaces of `spaced` (braille with some tone cells dropped) into `full` (the same
    braille with every tone cell and no spaces). None when `spaced` without its spaces is not `full`
    with only tone cells removed."""
    out, i, n = [], 0, len(full)
    cells = spaced.strip()
    for k, c in enumerate(cells):
        if c == " ":
            nxt = cells[k + 1] if k + 1 < len(cells) else ""
            while i < n and full[i] in TONES and (full[i] != nxt or (i + 1 < n and full[i + 1] == nxt)):
                out.append(full[i])
                i += 1
            out.append(" ")
            continue
        while i < n and full[i] != c:
            if full[i] not in TONES:
                return None
            out.append(full[i])
            i += 1
        if i >= n:
            return None
        out.append(c)
        i += 1
    if any(x not in TONES for x in full[i:]):
        return None
    return "".join(out) + full[i:]


def token_chunks(lengths: list[int], max_tokens: int) -> list[list[int]]:
    """Split example indices into chunks whose padded size (count x longest) stays within max_tokens;
    longest first. A single example longer than max_tokens is its own chunk."""
    order = sorted(range(len(lengths)), key=lambda i: -lengths[i])
    chunks, cur = [], []
    for i in order:
        if cur and (len(cur) + 1) * lengths[cur[0]] > max_tokens:
            chunks.append(cur)
            cur = []
        cur.append(i)
    if cur:
        chunks.append(cur)
    return chunks


def add_fulltone(recs: list[dict], data: str, split: str = "train") -> int:
    """Add `braille_fulltone` to each record: the corpus's Full-Tone braille of the same Chinese
    sentence (data/zh/Chinese-Braille-Dataset-Full-Tone, no word spaces) with the word spaces of the
    record's 10%-tone braille put back (restore_spaces), as scripts/zh_lora.py fulltone does for dev
    and test. Records that are not in the Full-Tone corpus or do not align get no field. Returns the
    number of records with the field."""
    import glob

    import pandas as pd
    full = {}
    for p in sorted(glob.glob(f"{data}/Chinese-Braille-Dataset-Full-Tone/data/{split}-*.parquet")):
        t = pd.read_parquet(p)
        full.update({"".join(z.split()): b.strip() for b, z in zip(t.braille_text, t.chinese_text)})
    n = 0
    for r in recs:
        fb = full.get(r["zh"])
        sp = restore_spaces("".join(fb.split()), r["braille"]) if fb is not None else None
        if sp is not None:
            r["braille_fulltone"] = sp
            n += 1
    return n


def damaged_train_braille(r: dict, p_max: float, rng) -> str:
    """Training input with damage augmentation: the sentence's full-tone braille (if it has one) or its
    10%-tone braille, each with probability 1/2, then one mixed damage draw (brltok.noise.mixed_noiser:
    a profile from flip / writing / ocr and a rate from U[0, p_max])."""
    from .noise import mixed_noiser
    base = r["braille"]
    if rng.random() < 0.5 and "braille_fulltone" in r:
        base = r["braille_fulltone"]
    return mixed_noiser(p_max, rng)(base)
