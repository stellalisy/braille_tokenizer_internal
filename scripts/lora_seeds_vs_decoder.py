"""Noise-trained plain LoRA over training seeds against the noisy-channel decoder (k=16, joint).

Per cell: LoRA accuracy per seed, mean and sample std over seeds; decoder accuracy; decoder minus the
seed-averaged LoRA with a paired 95% bootstrap interval over test items (10,000 resamples, seed 0;
the per-item LoRA score is the mean over seeds, so the interval covers test items, and the std column
shows seed spread).

    python scripts/lora_seeds_vs_decoder.py --seeds 0,1,2 --out exp/ci/lora_seeds_vs_decoder.json
"""
import argparse
import json
import sys

import numpy as np

sys.path.insert(0, ".")
DS = {"gsm8k": "math_verify", "commonsenseqa": "choice"}
CONDS = ("p0", "p10", "w10", "o10")


def load(path, ds):
    return np.array([float(json.loads(l)["metrics"][DS[ds]]) for l in open(path, encoding="utf8")])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--out", default="exp/ci/lora_seeds_vs_decoder.json")
    ap.add_argument("--reps", type=int, default=10000)
    a = ap.parse_args()
    from brltok.bootstrap import paired_ratio_ci
    seeds = [int(x) for x in a.seeds.split(",")]
    res = {}
    for g in (1, 2):
        for c in CONDS:
            for ds in DS:
                dec = load(f"exp/nc/g{g}/qa_qwen/{ds}_pipe_ncjoint_g{g}_{c}_details.jsonl", ds)
                lo = [load(f"exp/phaseC/g{g}_plainnz_lora_s{s}/eval/{ds}_g{g}_ascii_{c}_details.jsonl", ds) for s in seeds]
                assert all(len(x) == len(dec) for x in lo), (g, c, ds)
                per = [round(float(100 * x.mean()), 2) for x in lo]
                avg = np.mean(lo, axis=0)
                one = np.ones(len(dec))
                d = paired_ratio_ci(dec, one, avg, one, a.reps)
                row = {"decoder": round(float(100 * dec.mean()), 2), "lora_seeds": per,
                       "lora_mean": round(float(np.mean(per)), 2), "lora_std": round(float(np.std(per, ddof=1)), 2),
                       "diff_lo_hi_p": [round(float(x), 3) for x in d]}
                res[f"g{g}_{c}_{ds}"] = row
                print(f"g{g}_{c}_{ds}", row, flush=True)
        for ds in DS:
            pr = [round(float(100 * load(f"exp/phaseC/g{g}_plainnz_lora_s{s}/eval/{ds}_print_details.jsonl", ds).mean()), 2) for s in seeds]
            res[f"g{g}_print_{ds}"] = {"lora_seeds": pr}
            print(f"g{g}_print_{ds}", pr, flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
