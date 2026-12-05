"""Word-level spell correction of back-translated text, a baseline for the learned readers.

SymSpell (symspellpy) lookup within edit distance 2 against a frequency dictionary built from our
training corpus (data/phaseB/train.jsonl) plus the Stage A word list, with wordfreq frequencies for list
words. Allowed edit distance grows with word length (0 up to 2 letters, 1 up to 4, else 2), a common
SymSpell setting that keeps short tokens from being rewritten into frequent words. Only alphabetic tokens are touched: known words, numbers, punctuation and liblouis escape codes
are kept as they are; the case pattern of a corrected word is kept.
"""
from __future__ import annotations

import json
import re
from collections import Counter

WORD = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)*")


def build_counts(train_path: str | None = None, wordlist_path: str | None = None, scale: float = 1e9) -> Counter:
    counts = Counter()
    if train_path:
        for line in open(train_path, encoding="utf8"):
            counts.update(w.lower() for w in WORD.findall(json.loads(line)["text"]))
    if wordlist_path:
        from wordfreq import word_frequency
        for w in json.load(open(wordlist_path, encoding="utf8")):
            if WORD.fullmatch(w):
                counts[w.lower()] += max(1, round(word_frequency(w, "en") * scale))
    return counts


def _case_like(src: str, new: str) -> str:
    if src.isupper() and len(src) > 1:
        return new.upper()
    if src[:1].isupper():
        return new[:1].upper() + new[1:]
    return new


class SpellFixer:
    def __init__(self, counts: Counter, max_edit: int = 2):
        from symspellpy import SymSpell
        self.max_edit = max_edit
        self.sym = SymSpell(max_dictionary_edit_distance=max_edit, prefix_length=7)
        for w, c in counts.items():
            self.sym.create_dictionary_entry(w, c)
        self.known = set(counts)
        self.cache = {}

    def word(self, w: str) -> str:
        low = w.lower()
        if low in self.known:
            return w
        d = min(self.max_edit, 0 if len(low) <= 2 else 1 if len(low) <= 4 else 2)
        if d == 0:
            return w
        if low not in self.cache:
            from symspellpy import Verbosity
            sug = self.sym.lookup(low, Verbosity.TOP, max_edit_distance=d)
            self.cache[low] = sug[0].term if sug else None
        fix = self.cache[low]
        return _case_like(w, fix) if fix else w

    def __call__(self, text: str) -> str:
        return WORD.sub(lambda m: self.word(m.group(0)), text)
