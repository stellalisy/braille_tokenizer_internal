"""Angelina Braille Images (github.com/ilyaovodov/angelinadataset, commit e13038d): gold cells -> text,
and English-page selection.

Each image has gold boxes with dot patterns (CSV: left;top;right;bottom;label, label bit i = dot i+1).
Gold cells are laid out into lines and word spaces with the same fixed geometry rules as
scripts/realimg/obr_detect.py (boxes_to_text), so gold and recognized cell strings are comparable.
Most pages are Russian. A page counts as English when the liblouis English Grade 1 or Grade 2
back-translation of its gold cells has at least --min-hit of its alphabetic words in the English word
list (data/vocab/words_g1.jsonl); the better grade is recorded.

    python scripts/realbraille_angelina.py --root data/realbraille/angelina --out exp/realbraille/angelina_gold.jsonl
"""
import argparse
import csv
import glob
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, ".")


def read_gold(path):
    rows = []
    with open(path, encoding="utf8") as f:
        for r in csv.reader(f, delimiter=";"):
            if len(r) < 5 or not r[4].strip().lstrip("-").isdigit():
                continue
            l, t, rr, b, lab = float(r[0]), float(r[1]), float(r[2]), float(r[3]), int(r[4])
            if 1 <= lab <= 63:
                rows.append(((l + rr) / 2, (t + b) / 2, rr - l, b - t, lab))
    return rows


def layout(rows, space_mult=1.6):
    """Same rules as obr_detect.boxes_to_text, on (cx, cy, w, h, dots) tuples."""
    if not rows:
        return "", 0
    a = np.array([r[:4] for r in rows])
    lab = np.array([r[4] for r in rows])
    order = a[:, 1].argsort()
    a, lab = a[order], lab[order]
    thr = np.mean(a[:, 3]) / 2
    cuts = np.where(np.diff(a[:, 1]) > thr)[0] + 1
    lines = []
    for idx in np.split(np.arange(len(a)), cuts):
        idx = idx[a[idx, 0].argsort()]
        gaps = np.diff(a[idx, 0])
        med = np.median(gaps) if len(gaps) else 0
        s = chr(0x2800 + int(lab[idx[0]]))
        for k in range(1, len(idx)):
            if med > 0 and gaps[k - 1] > space_mult * med:
                s += " "
            s += chr(0x2800 + int(lab[idx[k]]))
        lines.append(s)
    return " ".join(lines), len(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-hit", type=float, default=0.6)
    a = ap.parse_args()
    from brltok import translate
    vocab = {json.loads(l)["text"].lower() for l in open("data/vocab/words_g1.jsonl", encoding="utf8")}
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    n_en = 0
    with open(a.out, "w", encoding="utf8") as f:
        for csvp in sorted(glob.glob(f"{a.root}/**/*.csv", recursive=True)):
            rel = os.path.relpath(csvp, a.root)
            if rel.startswith("not_braille"):
                continue
            gold, n_lines = layout(read_gold(csvp))
            best = (0.0, None, "")
            for g in (1, 2):
                try:
                    txt = translate.back(gold, g)
                except Exception:
                    continue
                ws = [w for w in re.findall(r"[A-Za-z]+", txt)]
                hit = sum(w.lower() in vocab for w in ws) / max(1, len(ws))
                if len(ws) >= 5 and hit > best[0]:
                    best = (hit, g, txt)
            en = best[0] >= a.min_hit
            n_en += en
            f.write(json.dumps({"id": rel[:-4], "image": rel[:-4] + ".jpg", "group": rel.split("/")[0],
                                "split_dir": "/".join(rel.split("/")[:2]), "gold_cells": gold, "n_lines": n_lines,
                                "english": en, "en_hit": round(best[0], 3), "grade": best[1],
                                "liblouis_gold": " ".join(best[2].split())}, ensure_ascii=False) + "\n")
    print("english pages:", n_en)


if __name__ == "__main__":
    main()
