"""Every cell of the paper's Table tab:nc with all answers at max_tokens 8192, next to the printed value.

Writes exp/nc/seeds/table_nc_8k.json and prints markdown. Also recomputes at 8192 the text claims that
rest on the table: recovery ranges, the correction baselines' recovery, the decoder's lead over the
baselines, the smallest lower bounds over the pipeline and the word reader, and the clean GSM8K cost.
PAPER holds the values printed in acl_latex.tex (CommonsenseQA, GSM8K), copied by hand.

    python scripts/table_nc_8k.py --out exp/nc/seeds/table_nc_8k.json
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
N = {"p0": "clean", "p10": "10% flips", "w10": "10% writing", "o10": "10% OCR"}
PAPER = {  # (model, grade, cond, row) -> (CommonsenseQA, GSM8K)
    ("qwen", 1, "p0", "pipeline"): (68.1, 81.5), ("qwen", 1, "p0", "word_reader"): (67.4, 79.9), ("qwen", 1, "p0", "decoder"): (68.0, 79.2),
    ("qwen", 1, "p10", "pipeline"): (36.0, 21.2), ("qwen", 1, "p10", "word_reader"): (57.7, 56.0), ("qwen", 1, "p10", "decoder"): (63.6, 59.5),
    ("qwen", 1, "w10", "pipeline"): (38.7, 23.5), ("qwen", 1, "w10", "word_reader"): (57.7, 52.9), ("qwen", 1, "w10", "decoder"): (62.2, 56.2),
    ("qwen", 1, "o10", "pipeline"): (40.2, 26.6), ("qwen", 1, "o10", "word_reader"): (52.4, 42.5), ("qwen", 1, "o10", "decoder"): (56.4, 49.1),
    ("qwen", 2, "p0", "pipeline"): (68.1, 80.7), ("qwen", 2, "p0", "word_reader"): (67.3, 80.4), ("qwen", 2, "p0", "decoder"): (68.1, 79.8),
    ("qwen", 2, "p10", "pipeline"): (36.8, 22.9), ("qwen", 2, "p10", "word_reader"): (56.4, 53.6), ("qwen", 2, "p10", "decoder"): (62.7, 59.7),
    ("qwen", 2, "w10", "pipeline"): (37.4, 23.5), ("qwen", 2, "w10", "word_reader"): (56.0, 50.6), ("qwen", 2, "w10", "decoder"): (62.8, 55.0),
    ("qwen", 2, "o10", "pipeline"): (42.3, 29.0), ("qwen", 2, "o10", "word_reader"): (52.4, 43.6), ("qwen", 2, "o10", "decoder"): (57.3, 50.3),
    ("llama", 1, "p0", "pipeline"): (71.0, 84.1), ("llama", 1, "p0", "decoder"): (70.6, 79.5),
    ("llama", 1, "p10", "pipeline"): (40.0, 24.4), ("llama", 1, "p10", "decoder"): (67.7, 64.4),
    ("llama", 1, "w10", "pipeline"): (44.1, 24.9), ("llama", 1, "w10", "decoder"): (67.1, 62.4),
    ("llama", 1, "o10", "pipeline"): (45.1, 30.6), ("llama", 1, "o10", "decoder"): (64.1, 56.5),
    ("llama", 2, "p0", "pipeline"): (70.9, 83.8), ("llama", 2, "p0", "decoder"): (70.9, 81.2),
    ("llama", 2, "p10", "pipeline"): (37.4, 26.2), ("llama", 2, "p10", "decoder"): (65.9, 64.7),
    ("llama", 2, "w10", "pipeline"): (41.9, 28.4), ("llama", 2, "w10", "decoder"): (66.4, 60.1),
    ("llama", 2, "o10", "pipeline"): (44.1, 31.5), ("llama", 2, "o10", "decoder"): (60.5, 56.1),
}
PAPER_PRINT = {"qwen": (68.3, 83.0), "llama": (70.8, 84.5)}


def path(model, row, ds, g, c):
    if row == "print":
        return f"exp/v2llm/{'print_pipe' if model == 'qwen' else 'llama_print_pipe_8k'}/{ds}_print_details.jsonl"
    if row == "pipeline":
        d = "exp/v2llm/print_pipe" if model == "qwen" else ("exp/v2llm/llama_print_pipe_8k" if g == 1 else "exp/v2llm/llama_pipe_g2_8k")
        return f"{d}/{ds}_pipe_g{g}_{c}_details.jsonl"
    if row == "word_reader":
        return f"exp/vocab/v2/g{g}_scratch_local_nonw_mix/llm_rescore/{ds}_g{g}_{c}_details.jsonl" if model == "qwen" else None
    if row == "decoder":
        return f"exp/nc/g{g}/qa_{model}_8k/{ds}_pipe_ncjoint_g{g}_{c}_details.jsonl"
    return f"exp/baselines/qa_{row}_{model}_8k/{ds}_pipe_{row}_g{g}_{c}_details.jsonl"


def load(p, ds):
    rows = [json.loads(l) for l in open(p, encoding="utf8")]
    return np.array([float(r["metrics"][M[ds]]) for r in rows]), [r["gold"] for r in rows]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="exp/nc/seeds/table_nc_8k.json")
    ap.add_argument("--reps", type=int, default=10000)
    a = ap.parse_args()
    from brltok.bootstrap import paired_ratio_ci

    def diff(x, y):
        one = np.ones(len(x))
        return [round(float(v), 2) for v in paired_ratio_ci(x, one, y, one, a.reps)]

    ROWS = ("pipeline", "word_reader", "decoder", "spell", "llmfix", "llmfix2")
    cells, claims = [], {"recovery": {}, "baseline_recovery": {}, "lead_over_baselines": [], "minus_pipeline_noisy": [],
                         "minus_word_reader_noisy": [], "clean_minus_pipeline": []}
    pr = {}
    for model in ("qwen", "llama"):
        for i, ds in enumerate(M):
            x, _ = load(path(model, "print", ds, 0, ""), ds)
            pr[(model, ds)] = 100 * x.mean()
            cells.append({"model": model, "dataset": ds, "row": "print", "acc_8k": round(pr[(model, ds)], 1), "paper": PAPER_PRINT[model][i], "n": len(x)})
        for g in (1, 2):
            for c in CONDS:
                for i, ds in enumerate(M):
                    got = {}
                    for row in ROWS:
                        p = path(model, row, ds, g, c)
                        if p is None or not os.path.exists(p):
                            continue
                        got[row] = load(p, ds)
                        pv = PAPER.get((model, g, c, row))
                        cells.append({"model": model, "grade": g, "cond": c, "dataset": ds, "row": row, "n": len(got[row][0]),
                                      "acc_8k": round(float(100 * got[row][0].mean()), 1), "paper": pv[i] if pv else None})
                    gold = got["pipeline"][1]
                    assert all(v[1] == gold for v in got.values()), (model, g, c, ds)
                    key = f"{model} G{g} {N[c]} {ds}"
                    pipe, dec = got["pipeline"][0], got["decoder"][0]
                    if c == "p0":
                        claims["clean_minus_pipeline"].append([key] + diff(dec, pipe))
                        continue
                    den = pr[(model, ds)] - 100 * pipe.mean()
                    claims["recovery"][key] = round(100 * (100 * dec.mean() - 100 * pipe.mean()) / den, 1)
                    claims["minus_pipeline_noisy"].append([key] + diff(dec, pipe))
                    if "word_reader" in got:
                        claims["minus_word_reader_noisy"].append([key] + diff(dec, got["word_reader"][0]))
                    for b in ("spell", "llmfix", "llmfix2"):
                        if b in got:
                            claims["baseline_recovery"][f"{b} | {key}"] = round(100 * (100 * got[b][0].mean() - 100 * pipe.mean()) / den, 1)
                            claims["lead_over_baselines"].append([f"{b} | {key}"] + diff(dec, got[b][0]))
    out = {"cells": cells, "claims": claims,
           "_meta": {"command": "python " + " ".join(sys.argv), "reps": a.reps, "liblouis": "3.32.0", "max_tokens": 8192,
                     "git_commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
                     "paper_values": "copied from Table tab:nc of acl_latex.tex"}}
    json.dump(out, open(a.out, "w"), indent=1)

    idx = {(x["model"], x.get("grade"), x.get("cond"), x["row"], x["dataset"]): x for x in cells}
    def cell(model, g, c, row):
        a_, b_ = idx.get((model, g, c, row, "commonsenseqa")), idx.get((model, g, c, row, "gsm8k"))
        if a_ is None:
            return ""
        new = f"{a_['acc_8k']:.1f} / {b_['acc_8k']:.1f}"
        if a_["paper"] is None:
            return new
        old = f"{a_['paper']:.1f} / {b_['paper']:.1f}"
        return f"{old} -> {new}" + ("" if old == new else " *")
    for model in ("qwen", "llama"):
        print(f"\nprint {model}: paper {PAPER_PRINT[model]} -> 8192 {idx[(model, None, None, 'print', 'commonsenseqa')]['acc_8k']} / {idx[(model, None, None, 'print', 'gsm8k')]['acc_8k']}")
        print("| Gr. | Input | Pipeline | Word reader | Noisy channel | Spell check | LLM correction | LLM correction 2 |\n|---|---|---|---|---|---|---|---|")
        for g in (1, 2):
            for c in CONDS:
                print(f"| {g} | {N[c]} | " + " | ".join(cell(model, g, c, r) for r in ROWS) + " |")
    print("\nCLAIMS")
    for model in ("qwen", "llama"):
        for ds in M:
            v = {k: x for k, x in claims["recovery"].items() if k.startswith(model) and k.endswith(ds)}
            lo, hi = min(v, key=v.get), max(v, key=v.get)
            print(f"recovery {model} {ds}: {v[lo]} ({lo}) to {v[hi]} ({hi})")
            for b in ("spell", "llmfix", "llmfix2"):
                w = {k: x for k, x in claims["baseline_recovery"].items() if k.startswith(b + " |") and f"| {model}" in k and k.endswith(ds)}
                if w:
                    hi = max(w, key=w.get)
                    print(f"  {b} recovery max: {w[hi]} ({hi}); min {min(w.values())}")
    for name in ("minus_pipeline_noisy", "minus_word_reader_noisy", "lead_over_baselines"):
        L = claims[name]
        print(name, "n", len(L), "smallest diff", min(L, key=lambda t: t[1]), "largest diff", max(L, key=lambda t: t[1]), "smallest lower bound", min(L, key=lambda t: t[2]))
    for t in claims["clean_minus_pipeline"]:
        print("clean", t)


if __name__ == "__main__":
    main()
