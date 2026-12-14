"""Decoder component ablation on test QA: accuracy and paired intervals (docs/reports/decoder_ablation.md).

Qwen3-1.7B answers at max_tokens 8192, reader seed 0. Per dataset, grade and condition, for variants
a (reader top-1), b (+ channel), c (+ braille prior), d (+ LLM prior instead), e (full): accuracy, and
paired 95% bootstrap intervals (10,000 resamples, seed 0) of variant minus pipeline, variant minus
full, and variant minus the noise-trained LoRA averaged per item over its three seeds. Also decoding
seconds per question from the decode metadata. Pairing relies on file order; gold answers are compared.

    python scripts/nc_ablation_ci.py --out exp/nc/ablation/ci.json
"""
import argparse
import glob
import json
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, ".")
M = {"commonsenseqa": "choice", "gsm8k": "math_verify"}
CONDS = ("p0", "p10", "w10", "o10")
VARS = "abcde"


def load(path, ds):
    rows = [json.loads(l) for l in open(path, encoding="utf8")]
    return np.array([float(r["metrics"][M[ds]]) for r in rows]), [r["gold"] for r in rows]


def var_path(v, g, c, ds):
    if v == "a":
        return f"exp/nc/g{g}/qa_qwen_8k/{ds}_pipe_nctop_g{g}_{c}_details.jsonl"
    if v == "e":
        return f"exp/nc/g{g}/qa_qwen_8k/{ds}_pipe_ncjoint_g{g}_{c}_details.jsonl"
    return f"exp/nc/g{g}/qa_abl_8k/{ds}_pipe_nc{v}_g{g}_{c}_details.jsonl"


def timing(g):
    """Seconds per question. full: whole test sets, variants b, c, d from this ablation's jobs and e from the
    original decode job (which also ran a per-word pass). subset: all variants on the same first items."""
    out = {"full": {}, "subset": {}}
    for path in sorted(glob.glob(f"exp/nc/g{g}/inputs_abl/decode_meta_*.json")):
        m = json.load(open(path))
        kind = "subset" if m.get("limit") else "full"
        for name, cell in m["cells"].items():
            n = cell["n"]
            row = out[kind].setdefault(name, {"n": n})
            row["a"] = round(cell["reader_seconds"] / n, 4)
            for v, st in cell["variants"].items():
                row[v] = round((cell["build_seconds"] + st["decode_seconds"]) / n, 4)
                row[f"{v}_rounds"] = st["rounds"]
                row[f"{v}_changed_words"] = st["changed"]
                if "differs_from_existing" in st:
                    row["e_items_differing_from_existing"] = st["differs_from_existing"]
            row["words"] = cell["words"]
            if "top_differs_from_existing" in cell:
                row["top_items_differing_from_existing"] = cell["top_differs_from_existing"]
    for c in CONDS:
        p = f"exp/nc/g{g}/inputs_qwen/decode_meta_{c}.json"
        if os.path.exists(p):
            m = json.load(open(p))
            n = 1319 + 1221
            out["full"][f"both/{c}"] = {"e_job_seconds_per_question": round(m["seconds"] / n, 4), "n": n,
                                         "note": "original job: build + per-word pass + joint decoding, both datasets"}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="exp/nc/ablation/ci.json")
    ap.add_argument("--reps", type=int, default=10000)
    a = ap.parse_args()
    from brltok.bootstrap import paired_ratio_ci
    os.makedirs(os.path.dirname(a.out), exist_ok=True)

    def diff(x, y):
        one = np.ones(len(x))
        return [round(float(v), 3 if i == 3 else 2) for i, v in enumerate(paired_ratio_ci(x, one, y, one, a.reps))]

    res = {}
    for ds in M:
        pr = float(100 * load(f"exp/v2llm/print_pipe/{ds}_print_details.jsonl", ds)[0].mean())
        for g in (1, 2):
            for c in CONDS:
                pipe, gold = load(f"exp/v2llm/print_pipe/{ds}_pipe_g{g}_{c}_details.jsonl", ds)
                lora = [load(f"exp/phaseC/g{g}_plainnz_lora_s{s}/eval/{ds}_g{g}_ascii_{c}_details.jsonl", ds) for s in (0, 1, 2)]
                assert all(x[1] == gold for x in lora)
                lavg = np.mean([x[0] for x in lora], axis=0)
                p = float(100 * pipe.mean())
                row = {"n": len(gold), "print": round(pr, 2), "pipeline": round(p, 2), "lora3": round(float(100 * lavg.mean()), 2)}
                sc = {}
                for v in VARS:
                    path = var_path(v, g, c, ds)
                    if not os.path.exists(path):
                        print("missing", path, flush=True)
                        continue
                    x, gx = load(path, ds)
                    assert gx == gold, path
                    sc[v] = x
                for v, x in sc.items():
                    acc = float(100 * x.mean())
                    row[v] = {"acc": round(acc, 2), "minus_pipeline": diff(x, pipe), "minus_lora3": diff(x, lavg)}
                    if "e" in sc and v != "e":
                        row[v]["minus_full"] = diff(x, sc["e"])
                    if c != "p0":
                        row[v]["recovered"] = round(100 * (acc - p) / (pr - p), 1)
                        if "a" in sc and "e" in sc and v not in "ae":   # share of the full decoder's gain over the reader
                            ga = float(100 * (sc["e"].mean() - sc["a"].mean()))
                            row[v]["share_of_full_gain_over_reader"] = round(100 * (acc - 100 * sc["a"].mean()) / ga, 1) if ga else None
                res[f"{ds}_g{g}_{c}"] = row
                print(f"{ds}_g{g}_{c}", json.dumps(row), flush=True)
    res["_timing"] = {f"g{g}": timing(g) for g in (1, 2)}
    res["_settings"] = {}
    for g in (1, 2):
        for path in sorted(glob.glob(f"exp/nc/g{g}/inputs_abl/decode_meta_*.json")):
            res["_settings"].setdefault(f"g{g}", {}).update(json.load(open(path))["settings"])
    res["_meta"] = {"command": "python " + " ".join(sys.argv), "reps": a.reps, "max_tokens": 8192, "liblouis": "3.32.0",
                    "git_commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()}
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
