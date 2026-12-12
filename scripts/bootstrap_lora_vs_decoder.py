"""Paired 95% bootstrap intervals: noisy-channel decoder (stock Qwen3-1.7B answers) minus the
noise-trained plain LoRA reading Braille ASCII directly. Items resampled, 10,000 resamples, seed 0.

    python scripts/bootstrap_lora_vs_decoder.py --out exp/ci/lora_vs_decoder.json
"""
import argparse
import json
import sys

import numpy as np

sys.path.insert(0, ".")
DS = {"gsm8k": "math_verify", "commonsenseqa": "choice"}
CONDS = ("p0", "p10", "w10", "o10")


def load(path, ds):
    rows = [json.loads(l) for l in open(path, encoding="utf8")]
    key = next((k for k in ("id", "idx", "index", "question_id") if k in rows[0]), None)
    ids = [r[key] for r in rows] if key else list(range(len(rows)))
    return ids, np.array([float(r["metrics"][DS[ds]]) for r in rows])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="exp/ci/lora_vs_decoder.json")
    ap.add_argument("--reps", type=int, default=10000)
    a = ap.parse_args()
    from brltok.bootstrap import paired_ratio_ci
    res = {}
    for g in (1, 2):
        for c in CONDS:
            for ds in DS:
                i1, dec = load(f"exp/nc/g{g}/qa_qwen/{ds}_pipe_ncjoint_g{g}_{c}_details.jsonl", ds)
                i2, lora = load(f"exp/phaseC/g{g}_plainnz_lora_s0/eval/{ds}_g{g}_ascii_{c}_details.jsonl", ds)
                assert i1 == i2, (g, c, ds)
                one = np.ones(len(dec))
                d = paired_ratio_ci(dec, one, lora, one, a.reps)
                res[f"g{g}_{c}_{ds}"] = {"decoder": round(100 * dec.mean(), 2), "lora": round(100 * lora.mean(), 2),
                                         "diff_lo_hi_p": [round(float(x), 3) for x in d]}
                print(f"g{g}_{c}_{ds}", res[f"g{g}_{c}_{ds}"], flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
