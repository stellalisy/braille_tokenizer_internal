"""Chinese braille with dropped tones (Phase E): data parsing, metrics, and the tone channel.

Chinese braille (GF 0019-2018, liblouis table zhcn-g1.ctb) writes each syllable as initial and final
cells followed by a tone cell (first to fourth tone: TONES). Writers drop most tone cells. The
Vision-Braille corpus keeps each tone with probability 0.1 ("10per-Tone").

The noisy-channel reader scores a candidate sentence y by, among other terms, the log probability that
the observed braille b arose from the full-tone braille c = liblouis(y) by deleting tone cells:
`tone_logp(b, c)`. Each tone cell of c is kept (log keep) or deleted (log (1 - keep)); any other
difference (a polyphonic character liblouis reads differently, punctuation conventions) costs `miss`
per cell. Best alignment (Viterbi), not a sum.
"""
from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np

TONES = "⠁⠂⠄⠆"
_CJK = re.compile(r"([　-〿㐀-䶿一-鿿豈-﫿＀-￯])")


def parse_vb(input_text: str, output_text: str):
    """Vision-Braille record -> (braille with spaces, Chinese without spaces). Both fields start with
    the record id (as a braille number word and as "<id>\\t")."""
    words = input_text.split()
    if words and words[0].startswith("⠼"):
        words = words[1:]
    zh = output_text.split("\t", 1)[-1]
    return " ".join(words), "".join(zh.split())


_HALF2FULL = str.maketrans({",": "，", ":": "：", ";": "；", "?": "？", "!": "！", "(": "（", ")": "）"})


def norm_zh(s: str) -> str:
    """Scoring normalization applied to every hypothesis and reference: whitespace removed (including
    the ideographic space) and half-width punctuation mapped to full width."""
    return "".join(s.split()).replace("\u3000", "").translate(_HALF2FULL)


def cjk_tokens(s: str) -> list[str]:
    """Tokenization for Chinese BLEU (as sacrebleu's "zh"): every CJK character or CJK punctuation
    mark is a token; other runs are split on whitespace."""
    return _CJK.sub(r" \1 ", s).split()


def corpus_bleu(hyps: list[str], refs: list[str], n: int = 4) -> float:
    """Corpus BLEU-n (percent), uniform weights, brevity penalty, no smoothing, on cjk_tokens of
    norm_zh text (so every CJK character is a token)."""
    match, total = [0] * n, [0] * n
    hl = rl = 0
    for h, r in zip(hyps, refs):
        ht, rt = cjk_tokens(norm_zh(h)), cjk_tokens(norm_zh(r))
        hl += len(ht)
        rl += len(rt)
        for k in range(1, n + 1):
            hc = Counter(tuple(ht[i:i + k]) for i in range(len(ht) - k + 1))
            rc = Counter(tuple(rt[i:i + k]) for i in range(len(rt) - k + 1))
            match[k - 1] += sum(min(v, rc[g]) for g, v in hc.items())
            total[k - 1] += max(0, len(ht) - k + 1)
    if min(match) == 0 or hl == 0:
        return 0.0
    logp = sum(math.log(m / t) for m, t in zip(match, total)) / n
    bp = 1.0 if hl > rl else math.exp(1 - rl / hl)
    return 100 * bp * math.exp(logp)


def edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
        prev = cur
    return prev[-1]


def cer(hyps: list[str], refs: list[str]) -> float:
    """Character error rate (percent) over the corpus, on norm_zh text."""
    e = n = 0
    for h, r in zip(hyps, refs):
        h, r = norm_zh(h), norm_zh(r)
        e += edit_distance(h, r)
        n += len(r)
    return 100 * e / max(1, n)


def tone_logp(obs: str, full: str, keep: float = 0.1, miss: float = -6.0) -> float:
    """Best-alignment log probability of observed braille `obs` given full-tone braille `full`
    (spaces and blank cells ignored): tone cells of `full` are kept (log keep) or deleted
    (log(1 - keep)); every other edit costs `miss`."""
    b = [c for c in obs if c not in " ⠀"]
    c = [x for x in full if x not in " ⠀"]
    m = len(c)
    lk, ld = math.log(keep), math.log(1 - keep)
    istone = np.array([x in TONES for x in c], dtype=bool)
    delc = np.where(istone, ld, miss)                 # cost of dropping c[j]
    cum = np.concatenate([[0.0], np.cumsum(delc)])    # cum[j] = cost of dropping c[0:j]
    carr = np.array(c, dtype=object)
    row = cum.copy()                                  # dp[0][j]: nothing observed yet, c[0:j] dropped
    for ch in b:
        matchc = np.where(carr == ch, np.where(istone, lk, 0.0), miss)   # match or substitute c[j-1]
        base = np.full(m + 1, -np.inf)
        base[1:] = row[:-1] + matchc
        base = np.maximum(base, row + miss)          # extra observed cell
        # dropping cells of c after the last match: dp[j] = max_k base[k] + (cum[j] - cum[k])
        row = cum + np.maximum.accumulate(base - cum)
    return float(row[m])
