"""English reader seeds, all cells at max_tokens 8192: GSM8K and CommonsenseQA, clean and 10% noise.

Per cell: decoder accuracy per reader seed, mean and sample std; seed-averaged decoder against the
seed-averaged noise-trained plain LoRA, the clean-trained plain LoRA (seed 0; clean and flips only) and
the liblouis pipeline, with paired 95% bootstrap intervals over test items (10,000 resamples, seed 0);
recovery (decoder - pipeline) / (print - pipeline) on noisy cells. Pairing relies on file order; gold
answers are compared across files as a check.

    python scripts/nc_reader_seeds_ci2.py --out exp/nc/seeds/ci_all_8k.json
"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, ".")
M = {"commonsenseqa": "choice", "gsm8k": "math_verify"}
CONDS = ("p0", "p10", "w10", "o10")


def load(path, ds):
    rows = [json.loads(l) for l in open(path, encoding="utf8")]
    return np.array([float(r["metrics"][M[ds]]) for r in rows]), [r["gold"] for r in rows]


def dec_path(s, g, c, ds):
    f = f"{ds}_pipe_ncjoint_g{g}_{c}_details.jsonl"
    if s == 0:
        return f"exp/nc/g{g}/qa_qwen_8k/{f}"
    sub = "qa_qwen_clean_8k" if c == "p0" else ("qa_qwen_8k" if ds == "gsm8k" else "qa_qwen_csqa_8k")
    return f"exp/nc/seeds/s{s}/g{g}/{sub}/{f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--out", default="exp/nc/seeds/ci_all_8k.json")
    ap.add_argument("--reps", type=int, default=10000)
    a = ap.parse_args()
    from brltok.bootstrap import paired_ratio_ci
    seeds = [int(x) for x in a.seeds.split(",")]

    def diff(x, y):
        one = np.ones(len(x))
        return [round(float(v), 2) for v in paired_ratio_ci(x, one, y, one, a.reps)]

    res = {}
    for ds in M:
        pr = float(100 * load(f"exp/v2llm/print_pipe/{ds}_print_details.jsonl", ds)[0].mean())
        for g in (1, 2):
            for c in CONDS:
                paths = [dec_path(s, g, c, ds) for s in seeds]
                if not all(os.path.exists(p) for p in paths):
                    print("missing", ds, g, c, [p for p in paths if not os.path.exists(p)], flush=True)
                    continue
                dec = [load(p, ds) for p in paths]
                pipe = load(f"exp/v2llm/print_pipe/{ds}_pipe_g{g}_{c}_details.jsonl", ds)
                lora = [load(f"exp/phaseC/g{g}_plainnz_lora_s{s}/eval/{ds}_g{g}_ascii_{c}_details.jsonl", ds) for s in (0, 1, 2)]
                gold = pipe[1]
                assert all(x[1] == gold for x in dec + lora), (ds, g, c)
                per = [round(float(100 * x[0].mean()), 2) for x in dec]
                davg = np.mean([x[0] for x in dec], axis=0)
                lavg = np.mean([x[0] for x in lora], axis=0)
                p = float(100 * pipe[0].mean())
                row = {"n": len(gold), "decoder_seeds": per, "decoder_mean": round(float(np.mean(per)), 2),
                       "decoder_std": round(float(np.std(per, ddof=1)), 2), "pipeline": round(p, 2),
                       "lora_seeds": [round(float(100 * x[0].mean()), 2) for x in lora], "lora_mean": round(float(100 * lavg.mean()), 2),
                       "avg_minus_lora3": diff(davg, lavg), "seed0_minus_lora3": diff(dec[0][0], lavg),
                       "per_seed_minus_lora3": [diff(x[0], lavg) for x in dec],
                       "avg_minus_pipeline": diff(davg, pipe[0]), "seed0_minus_pipeline": diff(dec[0][0], pipe[0]),
                       "per_seed_minus_pipeline": [diff(x[0], pipe[0]) for x in dec]}
                if c != "p0":
                    row["recovered_mean"] = round(100 * (float(np.mean(per)) - p) / (pr - p), 1)
                    row["recovered_seeds"] = [round(100 * (x - p) / (pr - p), 1) for x in per]
                cl = f"exp/phaseC/g{g}_plain_lora_s0/eval/{ds}_g{g}_ascii_{c}_details.jsonl"
                if os.path.exists(cl):
                    x, gx = load(cl, ds)
                    assert gx == gold
                    row["clean_lora_s0"] = round(float(100 * x.mean()), 2)
                    row["avg_minus_clean_lora"] = diff(davg, x)
                    row["seed0_minus_clean_lora"] = diff(dec[0][0], x)
                res[f"{ds}_g{g}_{c}"] = row
                print(f"{ds}_g{g}_{c}", json.dumps(row), flush=True)
    res["_meta"] = {"command": "python " + " ".join(sys.argv), "seeds": seeds, "reps": a.reps, "max_tokens": 8192, "liblouis": "3.32.0",
                    "git_commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()}
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
