"""Inputs for "Reading versus answering" (docs/reports/decoder_ablation.md): the liblouis side of the gated
system, so that another answering model can answer the gated system's inputs.

The gated system gives the answerer liblouis back-translation for questions the gate judges clean and the
decoder's reading otherwise. The decoder's readings are already files (exp/nc/g{g}/inputs_qwen,
inputs_curve). This writes, per grade and dataset, ONE file with the liblouis records of every question the
gate judged clean in any of the ten conditions (clean; 2, 5, 10% flips, writing, OCR), with print.jsonl
holding the matching print records in the same order (scripts/phaseA_eval.py reads the clean choices from
it by position) and index.json mapping each row to (condition, item). The gate is read as fit
(exp/nc/ablation/qgate.json); nothing is refit.

    python scripts/nc_rva_inputs.py
"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, ".")
CONDS = ("p0", "p2", "p5", "p10", "w2", "w5", "w10", "o2", "o5", "o10")


def pipe_path(ds, g, c):
    d = "data/curve_inputs" if c in ("p2", "p5", "w2", "o2") else "data/v2inputs"
    return f"{d}/{ds}/pipe_g{g}_{c}.jsonl"


def load(path):
    return [json.loads(l) for l in open(path, encoding="utf8")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate", default="exp/nc/ablation/qgate.json")
    a = ap.parse_args()
    from brltok import translate
    from brltok.nc_qgate import apply_gate
    gate = json.load(open(a.gate))
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    for g in (1, 2):
        rows = load(f"exp/nc/g{g}/qgate/test_features.jsonl")
        judged = apply_gate(gate[f"g{g}"], np.array([[r["lm"], r["rt"], r["dis"]] for r in rows]))
        out = f"exp/nc/g{g}/inputs_gated_rules"
        counts = {}
        for ds in ("gsm8k", "commonsenseqa"):
            os.makedirs(f"{out}/{ds}", exist_ok=True)
            prints = load(f"data/v2inputs/{ds}/print.jsonl")
            recs, prs, index = [], [], []
            for c in CONDS:
                pipe = load(pipe_path(ds, g, c))
                clean = sorted(r["i"] for r, j in zip(rows, judged) if r["ds"] == ds and r["cond"] == c and not j)
                assert len(pipe) == len(prints) == sum(r["ds"] == ds and r["cond"] == c for r in rows)
                for i in clean:
                    assert pipe[i].get("golden_answers") == prints[i].get("golden_answers"), (ds, g, c, i)
                    recs.append(pipe[i])
                    prs.append(prints[i])
                    index.append([c, i])
                counts[f"{ds}/{c}"] = len(clean)
            for name, rs in ((f"pipe_rules_g{g}.jsonl", recs), ("print.jsonl", prs)):
                with open(f"{out}/{ds}/{name}", "w", encoding="utf8") as f:
                    for r in rs:
                        f.write(json.dumps(r, ensure_ascii=False) + "\n")
            json.dump(index, open(f"{out}/{ds}/index.json", "w"))
        json.dump({"command": "python " + " ".join(sys.argv), "gate": a.gate, "chosen": gate[f"g{g}"]["chosen"],
                   "judged_clean": counts, "liblouis": translate.version(), "git_commit": commit},
                  open(f"{out}/manifest.json", "w"), indent=1)
        print(g, counts, flush=True)


if __name__ == "__main__":
    main()
