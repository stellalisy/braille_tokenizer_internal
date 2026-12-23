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


def _channel(profile: str, eps: float):
    """Cached brltok.channel.Channel tables (one per profile and error rate)."""
    key = (profile, eps)
    if key not in _CHANNELS:
        from .channel import Channel
        _CHANNELS[key] = Channel(profile, eps)
    return _CHANNELS[key]


_CHANNELS: dict = {}


def damage_tone_logp(obs: str, full: str, keep: float = 0.1, eps: float = 0.05, profile: str = "mix",
                     miss: float | None = None) -> float:
    """Best-alignment log probability of damaged, tone-dropped braille `obs` given a candidate's
    full-tone braille `full` (spaces and blank cells ignored, as in tone_logp).

    Two processes in sequence. Tone dropping: each tone cell of `full` is kept (log keep) or dropped
    (log(1 - keep)). Cell damage on what is left, with the tables of brltok.channel.Channel(profile,
    eps): a cell m is deleted (lD[m]), read as one observed cell x (lS[m, x]; x == m is the undamaged
    case), or followed by an extra observed cell x (lI[m, x]). Differences from Channel.logp: the best
    alignment instead of the sum (as tone_logp), the whole sentence instead of one word (liblouis does
    not reproduce the corpus's word spaces), and an extra cell may follow any emitted cell, not only an
    unchanged one. An extra cell before the first cell costs a random insertion. `miss`, if given, is a
    floor on every damage event (tone_logp's fixed penalty); None uses the tables alone.
    """
    ch = _channel(profile, eps)
    b = np.array([ord(x) - 0x2800 & 63 if 0x2800 <= ord(x) <= 0x28FF else 0 for x in obs if x not in " ⠀"], dtype=np.int64)
    cs = [x for x in full if x not in " ⠀"]
    c = np.array([ord(x) - 0x2800 & 63 if 0x2800 <= ord(x) <= 0x28FF else 0 for x in cs], dtype=np.int64)
    m, n = len(c), len(b)
    lk, ld = math.log(keep), math.log(1 - keep)
    istone = np.array([x in TONES for x in cs], dtype=bool)
    kept = np.where(istone, lk, 0.0)
    lD, lS, lI = ch.lD, ch.lS, ch.lI
    ins0 = float(lI[1:, 1:].min())                    # a random inserted cell
    if miss is not None:
        lD, lS, lI, ins0 = np.maximum(lD, miss), np.maximum(lS, miss), np.maximum(lI, miss), max(ins0, miss)
    delc = np.where(istone, np.maximum(ld, lk + lD[c]), lD[c]) if m else np.zeros(0)
    cum = np.concatenate([[0.0], np.cumsum(delc)])    # cum[j] = cost of losing c[0:j]
    if n == 0:
        return float(cum[m])
    sub = (lS[c[:, None], b[None, :]] + kept[:, None]).T    # [n, m]: c[j] read as b[i]
    ins = lI[c[:, None], b[None, :]].T                      # [n, m]: b[i] is an extra cell after c[j]
    row = cum.copy()                                  # dp[0][j]: nothing observed, c[0:j] lost
    emit = np.full(m + 1, -np.inf)                    # emit[j]: last observed cell came from c[j-1]
    for i in range(n):
        new = np.full(m + 1, -np.inf)
        new[1:] = np.maximum(row[:-1] + sub[i], emit[1:] + ins[i])
        new[0] = (i + 1) * ins0
        emit = new
        row = cum + np.maximum.accumulate(new - cum)  # then lose any run of following cells of c
    return float(row[m])

