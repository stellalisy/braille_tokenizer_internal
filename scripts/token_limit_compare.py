"""Decoder results answered at max_tokens 1024 (old) against the same inputs answered at 8192 (new).

The pipeline rows and the LoRA evals were always at 8192. Per cell: old and new accuracy, recovery
against the pipeline, and paired bootstrap differences (10,000 resamples, seed 0) against the
seed-averaged noise-trained LoRA and the correction baselines. Pairing relies on file order; gold
answers are compared across files as a check.

    python scripts/token_limit_compare.py --out exp/nc/seeds/token_limit.json
"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, ".")
M = {"gsm8k": "math_verify", "commonsenseqa": "choice"}
CONDS = ("p0", "p10", "w10", "o10")


def load(path, ds):
    rows = [json.loads(l) for l in open(path, encoding="utf8")]
    return np.array([float(r["metrics"][M[ds]]) for r in rows]), [r["gold"] for r in rows]


def acc(x):
    return round(float(100 * x.mean()), 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="exp/nc/seeds/token_limit.json")
    ap.add_argument("--reps", type=int, default=10000)
    a = ap.parse_args()
    from brltok.bootstrap import paired_ratio_ci

    def diff(x, y):
        one = np.ones(len(x))
        return [round(float(v), 3) for v in paired_ratio_ci(x, one, y, one, a.reps)]

    res = {}

    def put(k, row):
        res[k] = row
        print(k, json.dumps(row), flush=True)

    for ds in M:
        pr = {"qwen": acc(load(f"exp/v2llm/print_pipe/{ds}_print_details.jsonl", ds)[0])}
        for t, d in (("llama_1024", "exp/v2llm/llama_print_pipe"), ("llama_8k", "exp/v2llm/llama_print_pipe_8k")):
            p = f"{d}/{ds}_print_details.jsonl"
            if os.path.exists(p):
                pr[t] = acc(load(p, ds)[0])
        put(f"print_{ds}", pr)
        for g in (1, 2):
            for c in CONDS:
                pipe, gold = load(f"exp/v2llm/print_pipe/{ds}_pipe_g{g}_{c}_details.jsonl", ds)
                lora = [load(f"exp/phaseC/g{g}_plainnz_lora_s{s}/eval/{ds}_g{g}_ascii_{c}_details.jsonl", ds) for s in (0, 1, 2)]
                assert all(x[1] == gold for x in lora), (ds, g, c)
                lavg = np.mean([x[0] for x in lora], axis=0)
                row = {"pipeline_8k": acc(pipe), "lora3_8k": acc(lavg)}
                for tag, sub in (("1024", "qa_qwen"), ("8k", "qa_qwen_8k")):
                    p = f"exp/nc/g{g}/{sub}/{ds}_pipe_ncjoint_g{g}_{c}_details.jsonl"
                    if not os.path.exists(p):
                        continue
                    d, gd = load(p, ds)
                    assert gd == gold
                    row[f"dec_{tag}"] = acc(d)
                    row[f"dec_{tag}_minus_pipeline"] = diff(d, pipe)
                    row[f"dec_{tag}_minus_lora3"] = diff(d, lavg)
                    if c != "p0":
                        row[f"recovered_{tag}"] = round(100 * (acc(d) - acc(pipe)) / (pr["qwen"] - acc(pipe)), 1)
                    # reader seeds (GSM8K, noisy cells only)
                    ss = [(d, gd)]
                    for s in (1, 2):
                        q = f"exp/nc/seeds/s{s}/g{g}/{sub}/{ds}_pipe_ncjoint_g{g}_{c}_details.jsonl"
                        if os.path.exists(q):
                            ss.append(load(q, ds))
                    if len(ss) == 3:
                        assert all(x[1] == gold for x in ss)
                        per = [acc(x[0]) for x in ss]
                        davg = np.mean([x[0] for x in ss], axis=0)
                        row[f"dec3_{tag}_seeds"] = per
                        row[f"dec3_{tag}_mean_std"] = [round(float(np.mean(per)), 2), round(float(np.std(per, ddof=1)), 2)]
                        row[f"dec3_{tag}_minus_lora3"] = diff(davg, lavg)
                        row[f"dec3_{tag}_minus_pipeline"] = diff(davg, pipe)
                    # k=64 (OCR only)
                    k64 = f"exp/nc/g{g}/qa_qwen_k64{'_gsm' if ds == 'gsm8k' else ''}{'_8k' if tag == '8k' else ''}/{ds}_pipe_ncjoint_g{g}_{c}_details.jsonl"
                    if os.path.exists(k64):
                        k, gk = load(k64, ds)
                        assert gk == gold
                        row[f"k64_{tag}"] = acc(k)
                        row[f"k64_{tag}_minus_lora3"] = diff(k, lavg)
                        row[f"k64_{tag}_minus_k16"] = diff(k, d)
                    # correction baselines answered by Qwen3-1.7B
                    for b in ("spell", "llmfix", "llmfix2"):
                        q = f"exp/baselines/qa_{b}_qwen{'_8k' if tag == '8k' else ''}/{ds}_pipe_{b}_g{g}_{c}_details.jsonl"
                        if os.path.exists(q):
                            x, gx = load(q, ds)
                            assert gx == gold
                            row[f"{b}_{tag}"] = acc(x)
                            row[f"dec_{tag}_minus_{b}"] = diff(d, x)
                put(f"qwen_{ds}_g{g}_{c}", row)
                # Llama 3.1 8B decodes and answers; its pipeline rows were at 1024 too
                row = {}
                for tag, suf in (("1024", ""), ("8k", "_8k")):
                    pd = ("exp/v2llm/llama_print_pipe" if g == 1 else "exp/v2llm/llama_pipe_g2") + suf
                    pp = f"{pd}/{ds}_pipe_g{g}_{c}_details.jsonl"
                    dp = f"exp/nc/g{g}/qa_llama{suf}/{ds}_pipe_ncjoint_g{g}_{c}_details.jsonl"
                    if not (os.path.exists(pp) and os.path.exists(dp)):
                        continue
                    lp, g1 = load(pp, ds)
                    ld, g2 = load(dp, ds)
                    assert g1 == g2
                    row[f"pipeline_{tag}"] = acc(lp)
                    row[f"dec_{tag}"] = acc(ld)
                    row[f"dec_{tag}_minus_pipeline"] = diff(ld, lp)
                    pk = f"llama_{tag}"
                    if c != "p0" and pk in pr:
                        row[f"recovered_{tag}"] = round(100 * (acc(ld) - acc(lp)) / (pr[pk] - acc(lp)), 1)
                    for b in ("spell", "llmfix", "llmfix2"):
                        q = f"exp/baselines/qa_{b}_llama{suf}/{ds}_pipe_{b}_g{g}_{c}_details.jsonl"
                        if os.path.exists(q):
                            x, gx = load(q, ds)
                            assert gx == g1
                            row[f"{b}_{tag}"] = acc(x)
                            row[f"dec_{tag}_minus_{b}"] = diff(ld, x)
                put(f"llama_{ds}_g{g}_{c}", row)
    res["_meta"] = {"command": "python " + " ".join(sys.argv), "reps": a.reps, "liblouis": "3.32.0",
                    "git_commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()}
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
