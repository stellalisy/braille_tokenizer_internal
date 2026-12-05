"""Word accuracy with 95% bootstrap intervals (resampling items, 10,000 draws, seed 0) for per-item reader
scores written by scripts/realbraille_read.py, plus paired intervals for reader differences.\nWith --rescore, items are rescored from the saved readings after mapping typographic quotes in the print\nto ASCII (the scorer keeps only the ASCII apostrophe, so \u201cit\u2019s\u201d would otherwise count as \u201cits\u201d).

    python scripts/realbraille_bootstrap.py --inp exp/realbraille/nls_read_qwen_human.jsonl ... --out exp/realbraille/nls_bootstrap.json
"""
import argparse
import json

import sys

import numpy as np

sys.path.insert(0, "scripts/realimg")
from realimg_score import score  # noqa: E402

QUOTES = str.maketrans({"\u2019": "'", "\u2018": "'", "\u201c": '"', "\u201d": '"'})

PAIRS = (("nc_joint", "liblouis"), ("nc_joint", "token_r2"), ("nc_joint", "nc_top"), ("token_r2", "liblouis"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--draws", type=int, default=10000)
    ap.add_argument("--rescore", action="store_true", help="rescore reads with typographic quotes normalized")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    rows = [json.loads(l) for f in a.inp for l in open(f, encoding="utf8")]
    if a.rescore:   # print with typographic apostrophes: score() keeps only ASCII ', so normalize first
        for r in rows:
            gold = r["print"].translate(QUOTES)
            r["scores"] = {k: list(score(t, gold)) for k, t in r["reads"].items()}
    out = {}
    for cond in sorted({r["cond"] for r in rows}):
        rs = [r for r in rows if r["cond"] == cond]
        readers = sorted(rs[0]["scores"])
        ok = {k: np.array([r["scores"][k][0] for r in rs], float) for k in readers}
        n = np.array([r["scores"][readers[0]][1] for r in rs], float)
        idx = rng.integers(0, len(rs), size=(a.draws, len(rs)))
        res = {}
        for k in readers:
            bs = 100 * ok[k][idx].sum(1) / n[idx].sum(1)
            res[k] = {"word_acc": round(100 * ok[k].sum() / n.sum(), 2),
                      "ci95": [round(float(np.percentile(bs, 2.5)), 2), round(float(np.percentile(bs, 97.5)), 2)]}
        for x, y in PAIRS:
            if x in ok and y in ok:
                d = 100 * (ok[x][idx].sum(1) - ok[y][idx].sum(1)) / n[idx].sum(1)
                res[f"{x}-{y}"] = {"diff": round(100 * (ok[x].sum() - ok[y].sum()) / n.sum(), 2),
                                   "ci95": [round(float(np.percentile(d, 2.5)), 2), round(float(np.percentile(d, 97.5)), 2)]}
        out[cond] = {"items": len(rs), "label_words": int(n.sum()), **res}
        print(cond, json.dumps(res))
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
