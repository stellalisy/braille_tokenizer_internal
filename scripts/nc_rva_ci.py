"""Reading versus answering (docs/reports/decoder_ablation.md): hold the answering model fixed and compare
readers. The noise-trained plain LoRA (three seeds, per-item mean) answers from the original print, from the
full decoder's reading, from the gated system's input, and from braille directly (its own reading); the stock
Qwen3-1.7B answers the same print inputs. Paired 95% bootstrap over test items, 10,000 resamples, seed 0.

  (i)   LoRA on print minus stock on print              the answering gain from fine-tuning
  (ii)  decoder-then-LoRA minus LoRA reading braille    who reads better, answerer fixed (also gated-then-LoRA)
  (iii) decoder-then-LoRA minus decoder-then-stock      the same gain measured on decoder output

    python scripts/nc_rva_ci.py --out exp/nc/ablation/read_vs_answer.json
"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")
M = {"commonsenseqa": "choice", "gsm8k": "math_verify"}
DS = {"gsm8k": "GSM8K", "commonsenseqa": "CSQA"}
TYPES = {"p": "flips", "w": "writing", "o": "OCR"}
RATES = (0, 2, 5, 10)
SEEDS = (0, 1, 2)



def f1(x, sign=False, places="0.1"):
    """x rounded once, half up, from the stored 6-decimal value (never from an already rounded number)."""
    from decimal import Decimal, ROUND_HALF_UP
    q = Decimal(repr(round(float(x), 6))).quantize(Decimal(places), rounding=ROUND_HALF_UP)
    return f"{q:+}" if sign else str(q)


def f0(x):
    return f1(x, places="1")


def load(path, ds):
    rows = [json.loads(l) for l in open(path, encoding="utf8")]
    return np.array([float(r["metrics"][M[ds]]) for r in rows]), [r["gold"] for r in rows]


def ci(d):
    s = f"{f1(d[0], True)} [{f1(d[1])}, {f1(d[2])}]"
    return s if (d[1] > 0 or d[2] < 0) else s + " n.s."


def verdict(d):
    return "ahead" if d[1] > 0 else "behind" if d[2] < 0 else "level"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="exp/nc/ablation/read_vs_answer.json")
    ap.add_argument("--gate", default="exp/nc/ablation/qgate.json")
    ap.add_argument("--reps", type=int, default=10000)
    a = ap.parse_args()
    from brltok.bootstrap import paired_ratio_ci
    from brltok.nc_qgate import apply_gate, route
    from nc_curve_ci import paths

    def diff(x, y):
        one = np.ones(len(x))
        return [round(float(v), 6) for i, v in enumerate(paired_ratio_ci(x, one, y, one, a.reps))]

    def pc(x):
        return round(float(100 * np.mean(x)), 6)

    gate = json.load(open(a.gate))
    res = {"print": {}, "cells": {}}
    for g in (1, 2):
        L = [f"exp/phaseC/g{g}_plainnz_lora_s{s}" for s in SEEDS]
        rows = [json.loads(l) for l in open(f"exp/nc/g{g}/qgate/test_features.jsonl", encoding="utf8")]
        judged = apply_gate(gate[f"g{g}"], np.array([[r["lm"], r["rt"], r["dis"]] for r in rows]))
        key = {(r["ds"], r["cond"], r["i"]): k for k, r in enumerate(rows)}
        for ds in DS:
            sp, gold = load(f"exp/v2llm/print_pipe/{ds}_print_details.jsonl", ds)
            lp = [load(f"{d}/eval/{ds}_print_details.jsonl", ds) for d in L]
            assert all(x[1] == gold for x in lp)
            lpa = np.mean([x[0] for x in lp], axis=0)
            res["print"][f"{ds}_g{g}"] = {"n": len(gold), "stock": pc(sp), "lora3": pc(lpa), "lora_seeds": [pc(x[0]) for x in lp],
                                          "lora_minus_stock": diff(lpa, sp), "per_seed_minus_stock": [diff(x[0], sp) for x in lp]}
            index = json.load(open(f"exp/nc/g{g}/inputs_gated_rules/{ds}/index.json"))
            rules = [load(f"{d}/eval_gated_rules/{ds}_pipe_rules_g{g}_details.jsonl", ds) for d in L]
            assert all(len(x[0]) == len(index) for x in rules)
            pos = {(c, i): k for k, (c, i) in enumerate(index)}
            for tag in TYPES:
                for rate in RATES:
                    c = "p0" if rate == 0 else f"{tag}{rate}"
                    old = c in ("p0", "p10", "w10", "o10")
                    pp, dp, bp = paths(ds, g, c)
                    pipe_s, gold = load(pp, ds)
                    dec_s, gd = load(dp, ds)
                    brl = [load(x, ds) for x in bp]
                    dl = [load(f"{d}/{'eval_dec' if old else 'eval_dec_curve'}/{ds}_pipe_{'ncjoint' if old else 'nce'}_g{g}_{c}_details.jsonl", ds) for d in L]
                    assert gd == gold and all(x[1] == gold for x in brl + dl), (ds, g, c)
                    jn = judged[[key[(ds, c, i)] for i in range(len(gold))]]
                    gl = []
                    for (x, _), (rs, rg) in zip(dl, rules):      # gated input answered by the LoRA, per seed
                        y = x.copy()
                        for i in np.flatnonzero(~jn):
                            k = pos[(c, int(i))]
                            assert rg[k] == gold[i], (ds, g, c, i)
                            y[i] = rs[k]
                        gl.append(y)
                    assert len(pos) and sum((cc == c) for cc, _ in index) == int((~jn).sum())
                    B, D, Gt = (np.mean(v, axis=0) for v in ([x[0] for x in brl], [x[0] for x in dl], gl))
                    gs = route(jn, pipe_s, dec_s)
                    res["cells"][f"{ds}_g{g}_{tag}_{rate}"] = {
                        "n": len(gold), "lora_braille": pc(B), "decoder_lora": pc(D), "gated_lora": pc(Gt), "lora_print": pc(lpa),
                        "decoder_stock": pc(dec_s), "gated_stock": pc(gs), "stock_print": pc(sp),
                        "decoder_lora_seeds": [pc(x[0]) for x in dl], "lora_braille_seeds": [pc(x[0]) for x in brl],
                        "decoder_lora_minus_lora_braille": diff(D, B), "gated_lora_minus_lora_braille": diff(Gt, B),
                        "decoder_lora_minus_decoder_stock": diff(D, dec_s), "gated_lora_minus_gated_stock": diff(Gt, gs),
                        "gated_lora_minus_decoder_lora": diff(Gt, D),
                        "decoder_lora_minus_lora_print": diff(D, lpa), "lora_braille_minus_lora_print": diff(B, lpa)}
    cells = [(ds, g, tag, rate) for ds in DS for g in (1, 2) for tag in TYPES for rate in RATES if rate or tag == "p"]
    counts = {}
    for k in ("decoder_lora_minus_lora_braille", "gated_lora_minus_lora_braille"):
        for rate in RATES:
            v = [verdict(res["cells"][f"{ds}_g{g}_{tag}_{r}"][k]) for ds, g, tag, r in cells if r == rate]
            counts[f"{k}_{rate}"] = {x: v.count(x) for x in ("ahead", "level", "behind")}
    res["counts"] = counts
    res["_meta"] = {"command": "python " + " ".join(sys.argv), "reps": a.reps, "gate": a.gate, "liblouis": "3.32.0",
                    "git_commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()}
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)

    def nm(tag, rate):
        return f"{TYPES[tag]} | {rate}%" if rate else "clean | 0%"
    print("### print\n\n| Data | LoRA grade | Stock on print | LoRA on print, seeds 0 / 1 / 2 | LoRA mean | LoRA minus stock |\n|---|---|---|---|---|---|")
    for ds in DS:
        for g in (1, 2):
            r = res["print"][f"{ds}_g{g}"]
            print(f"| {DS[ds]} | {g} | {f1(r['stock'])} | " + " / ".join(f"{f1(x)}" for x in r["lora_seeds"]) + f" | {f1(r['lora3'])} | {ci(r['lora_minus_stock'])} |")
    print("\n### accuracy\n\n| Data | Gr. | Noise | Rate | LoRA reads braille | Decoder then LoRA | Gated then LoRA | Decoder then stock | Gated then stock | LoRA on print |\n|---|---|---|---|---|---|---|---|---|---|")
    for ds, g, tag, rate in cells:
        r = res["cells"][f"{ds}_g{g}_{tag}_{rate}"]
        print(f"| {DS[ds]} | {g} | {nm(tag, rate)} | " + " | ".join(f"{f1(r[k])}" for k in ("lora_braille", "decoder_lora", "gated_lora", "decoder_stock", "gated_stock", "lora_print")) + " |")
    print("\n### intervals\n\n| Data | Gr. | Noise | Rate | Decoder then LoRA minus LoRA reading braille | Gated then LoRA minus LoRA reading braille | Decoder then LoRA minus decoder then stock | Gated then LoRA minus gated then stock |\n|---|---|---|---|---|---|---|---|")
    for ds, g, tag, rate in cells:
        r = res["cells"][f"{ds}_g{g}_{tag}_{rate}"]
        print(f"| {DS[ds]} | {g} | {nm(tag, rate)} | " + " | ".join(ci(r[k]) for k in ("decoder_lora_minus_lora_braille", "gated_lora_minus_lora_braille", "decoder_lora_minus_decoder_stock", "gated_lora_minus_gated_stock")) + " |")
    print("\n### reading loss against the same answerer on print\n\n| Data | Gr. | Noise | Rate | Decoder then LoRA minus LoRA on print | LoRA reading braille minus LoRA on print |\n|---|---|---|---|---|---|")
    for ds, g, tag, rate in cells:
        r = res["cells"][f"{ds}_g{g}_{tag}_{rate}"]
        print(f"| {DS[ds]} | {g} | {nm(tag, rate)} | {ci(r['decoder_lora_minus_lora_print'])} | {ci(r['lora_braille_minus_lora_print'])} |")
    print("\n### counts\n\n| Rate | Cells | Decoder then LoRA: ahead / level / behind | Gated then LoRA: ahead / level / behind |\n|---|---|---|---|")
    for rate in RATES:
        d, gt = counts[f"decoder_lora_minus_lora_braille_{rate}"], counts[f"gated_lora_minus_lora_braille_{rate}"]
        print(f"| {rate}% | {sum(d.values())} | {d['ahead']} / {d['level']} / {d['behind']} | {gt['ahead']} / {gt['level']} / {gt['behind']} |")


if __name__ == "__main__":
    main()
