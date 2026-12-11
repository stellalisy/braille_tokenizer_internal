"""Word boundaries of detected braille against a reference (docs/reports/photo_boundaries.md).

A braille string here is normalized: cells, with single spaces between words."""
from __future__ import annotations


def align_path(a: str, b: str) -> list[tuple[int, int]]:
    """Levenshtein alignment of cell strings a and b (no blanks). Returns the path as (i, j) points from
    (0, 0) to (len(a), len(b)); ties prefer a match or substitution, then skipping a cell of a."""
    m, n = len(a), len(b)
    d = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        d[i][0] = i
    for j in range(n + 1):
        d[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            d[i][j] = min(d[i - 1][j - 1] + (a[i - 1] != b[j - 1]), d[i - 1][j] + 1, d[i][j - 1] + 1)
    i, j, path = m, n, [(m, n)]
    while i or j:
        if i and j and d[i][j] == d[i - 1][j - 1] + (a[i - 1] != b[j - 1]):
            i, j = i - 1, j - 1
        elif i and d[i][j] == d[i - 1][j] + 1:
            i -= 1
        else:
            j -= 1
        path.append((i, j))
    return path[::-1]


def boundaries(s: str) -> tuple[str, list[int]]:
    """Cells of s without blanks, and the word-start offsets after the first word."""
    ws = s.split()
    out, pos = [], 0
    for w in ws[:-1]:
        pos += len(w)
        out.append(pos)
    return "".join(ws), out


def project_boundaries(detected: str, ref: str) -> list[str]:
    """Re-segment `detected` at the word boundaries of `ref`: one (possibly empty) detected segment per
    reference word. Where the alignment leaves a choice (cells inserted at a boundary), a boundary the
    detection already has is preferred, else inserted cells go to the following word."""
    a, da = boundaries(detected)
    b, rb = boundaries(ref)
    if not b:
        return []
    at = {}
    for i, j in align_path(a, b):
        at.setdefault(j, []).append(i)
    have = set(da)
    cuts = []
    for j in rb:
        opts = at[j]
        cuts.append(next((i for i in opts if i in have), opts[0]))
    segs, prev = [], 0
    for c in cuts + [len(a)]:
        c = max(c, prev)
        segs.append(a[prev:c])
        prev = c
    return segs


def intact_words(detected: str, ref: str) -> list[bool]:
    """Per reference word: do both of its boundaries, and no boundary inside it, exist in the detection?"""
    a, da = boundaries(detected)
    have = set(da) | {0, len(a)}
    segs = project_boundaries(detected, ref)
    out, pos = [], 0
    for s in segs:
        lo, hi = pos, pos + len(s)
        out.append(bool(s) and lo in have and hi in have and not any(lo < x < hi for x in have))
        pos = hi
    return out
