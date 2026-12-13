"""Seed variation of the English noisy-channel reader (GSM8K, 10% noise, k=16, joint, Qwen3-1.7B).

Per grade and noise profile: decoder accuracy per reader seed, mean and sample std; the seed-averaged
decoder against the seed-averaged noise-trained plain LoRA and against the liblouis pipeline, with paired
95% bootstrap intervals over test items (10,000 resamples, seed 0; the per-item score of a system is its
mean over seeds). Files have no item ids, so pairing relies on file order; gold answers are compared
across files as a check. Recovery is (decoder - pipeline) / (print - pipeline) with print 83.0.

    python scripts/nc_reader_seeds_ci.py --seeds 0,1,2 --out exp/nc/seeds/ci_gsm8k.json
"""
import argparse
import json
import subprocess
import sys

import numpy as np

sys.path.insert(0, ".")
CONDS = ("p10", "w10", "o10")
PRINT = 83.0


def load(path):
    rows = [json.loads(l) for l in open(path, encoding="utf8")]
    return np.array([float(r["metrics"]["math_verify"]) for r in rows]), [r["gold"] for r in rows]


def dec_path(s, g, c):
    root = f"exp/nc/g{g}" if s == 0 else f"exp/nc/seeds/s{s}/g{g}"
    return f"{root}/qa_qwen/gsm8k_pipe_ncjoint_g{g}_{c}_details.jsonl"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--lora-seeds", default="0,1,2")
    ap.add_argument("--out", default="exp/nc/seeds/ci_gsm8k.json")
    ap.add_argument("--reps", type=int, default=10000)
    a = ap.parse_args()
    from brltok.bootstrap import paired_ratio_ci
    seeds = [int(x) for x in a.seeds.split(",")]
    lseeds = [int(x) for x in a.lora_seeds.split(",")]
    res = {}
    for g in (1, 2):
        for c in CONDS:
            dec = [load(dec_path(s, g, c)) for s in seeds]
            lora = [load(f"exp/phaseC/g{g}_plainnz_lora_s{s}/eval/gsm8k_g{g}_ascii_{c}_details.jsonl") for s in lseeds]
            pipe = load(f"exp/v2llm/print_pipe/gsm8k_pipe_g{g}_{c}_details.jsonl")
            gold = dec[0][1]
            assert all(x[1] == gold for x in dec + lora + [pipe]), (g, c)
            one = np.ones(len(gold))
            per = [round(float(100 * x[0].mean()), 2) for x in dec]
            lper = [round(float(100 * x[0].mean()), 2) for x in lora]
            davg = np.mean([x[0] for x in dec], axis=0)
            lavg = np.mean([x[0] for x in lora], axis=0)
            f = lambda t: [round(float(x), 3) for x in t]
            row = {
                "n": len(gold),
                "decoder_seeds": per, "decoder_mean": round(float(np.mean(per)), 2),
                "decoder_std": round(float(np.std(per, ddof=1)), 2) if len(per) > 1 else None,
                "lora_seeds": lper, "lora_mean": round(float(np.mean(lper)), 2),
                "pipeline": round(float(100 * pipe[0].mean()), 2),
                "avg_decoder_minus_avg_lora": f(paired_ratio_ci(davg, one, lavg, one, a.reps)),
                "seed0_decoder_minus_avg_lora": f(paired_ratio_ci(dec[0][0], one, lavg, one, a.reps)),
                "avg_decoder_minus_pipeline": f(paired_ratio_ci(davg, one, pipe[0], one, a.reps)),
            }
            row["per_seed_minus_avg_lora"] = [f(paired_ratio_ci(x[0], one, lavg, one, a.reps)) for x in dec]
            p = row["pipeline"]
            row["recovered_pct"] = round(100 * (row["decoder_mean"] - p) / (PRINT - p), 1)
            row["recovered_pct_seeds"] = [round(100 * (x - p) / (PRINT - p), 1) for x in per]
            res[f"g{g}_{c}"] = row
            print(f"g{g}_{c}", json.dumps(row), flush=True)
    res["_meta"] = {"command": "python " + " ".join(sys.argv), "seeds": seeds, "lora_seeds": lseeds, "reps": a.reps,
                    "git_commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
                    "liblouis": "3.32.0", "print_gsm8k": PRINT}
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
