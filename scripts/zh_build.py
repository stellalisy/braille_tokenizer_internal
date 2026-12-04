"""Chinese braille data for Phase E, from the Vision-Braille corpus (Wu et al., arXiv 2407.06048;
huggingface.co/datasets/Violet-yo/Chinese-Braille-Dataset-{10per-Tone,No-Tone}, Apache-2.0; Leipzig
news sentences brailled with the China Braille Online Platform tools, then 90% / 100% of tone cells
removed at random by the authors).

Writes data/zh/{train,dev,test}.jsonl with fields
  id, zh (Chinese, spaces removed), braille (10%-tone braille, spaces between braille words),
  braille_notone (same sentence, all tones removed; dev and test only), raw / raw_notone (the
  original input strings with the id; dev and test only, for the released Vision-Braille mT5), full (liblouis zhcn-g1 forward
  translation of zh, full tone; train subset for the braille prior, dev and test)
  train  every 10per-Tone training sentence with at most 384 cells and 192 characters
  dev    1,000 validation sentences, seeded sample (tuning only)
  test   2,000 test sentences, seeded sample (every method is scored on exactly these)
`full` is filled for the first --n-full training sentences (shuffled with the seed).

    python scripts/zh_build.py --src data/zh --out data/zh
"""
import argparse
import json
import multiprocessing as mp
import os
import random
import subprocess
import sys

sys.path.insert(0, ".")

SEED = "zh-phaseE"
REV = {"10per": "d2545e5373fc1334d86187b81850a8bf9172b227", "notone": "d45f6a8913b8bb1f2ffd1ce07610ad58b4660086"}


def forward(zh):
    import louis
    return louis.translateString(["unicode.dis", "zhcn-g1.ctb"], zh).replace("⠀", " ")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/zh")
    ap.add_argument("--out", default="data/zh")
    ap.add_argument("--n-dev", type=int, default=1000)
    ap.add_argument("--n-test", type=int, default=2000)
    ap.add_argument("--n-full", type=int, default=200000)
    a = ap.parse_args()
    import pandas as pd
    from brltok import translate
    from brltok.zh import parse_vb

    def load(name, split):
        d = "10per-Tone" if name == "10per" else "No-Tone"
        t = pd.read_parquet(f"{a.src}/Chinese-Braille-Dataset-{d}/data/{split}-00000-of-00001.parquet")
        return list(zip(t.input_text, t.output_text))

    rng = random.Random(SEED)
    out = {}
    tr = []
    for inp, outp in load("10per", "train"):
        b, z = parse_vb(inp, outp)
        if b and z and len(b) <= 384 and len(z) <= 192:
            tr.append({"id": outp.split("\t", 1)[0], "zh": z, "braille": b})
    rng.shuffle(tr)
    out["train"] = tr
    for split, name, n in (("validation", "dev", a.n_dev), ("test", "test", a.n_test)):
        t10, t0 = load("10per", split), load("notone", split)
        assert len(t10) == len(t0)
        idx = sorted(rng.sample(range(len(t10)), n))
        recs = []
        for i in idx:
            b, z = parse_vb(*t10[i])
            b0, z0 = parse_vb(*t0[i])
            assert z == z0 and t10[i][1].split("\t")[0] == t0[i][1].split("\t")[0], i
            recs.append({"id": t10[i][1].split("\t", 1)[0], "zh": z, "braille": b, "braille_notone": b0,
                         "raw": t10[i][0], "raw_notone": t0[i][0]})
        out[name] = recs
    todo = out["dev"] + out["test"] + out["train"][: a.n_full]
    with mp.Pool(16) as pool:
        fulls = pool.map(forward, [r["zh"] for r in todo], chunksize=500)
    for r, f in zip(todo, fulls):
        r["full"] = f
    os.makedirs(a.out, exist_ok=True)
    for name, recs in out.items():
        with open(f"{a.out}/{name}.jsonl", "w", encoding="utf8") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    json.dump({"command": "python " + " ".join(sys.argv), "seed": SEED, "source_revisions": REV,
               "counts": {k: len(v) for k, v in out.items()}, "n_full": a.n_full,
               "liblouis": translate.version(), "table": "zhcn-g1.ctb",
               "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()},
              open(f"{a.out}/manifest.json", "w"), indent=1)
    print({k: len(v) for k, v in out.items()})


if __name__ == "__main__":
    main()
