"""Noise-rate curve at 0, 2, 5, 10% for pipeline, full decoder, gated system and the three-seed
noise-trained LoRA (docs/reports/decoder_ablation.md, section "Noise-rate curve").

The gate is read from exp/nc/ablation/qgate.json exactly as it was fit (scripts/nc_qgate.py); nothing is
refit. Paired 95% bootstrap intervals over test items, 10,000 resamples, seed 0. Also a dev-only table of
alternative thresholds (false alarms on clean dev questions against misses at 2, 5, 10%).

    python scripts/nc_curve_ci.py --out exp/nc/ablation/curve.json
"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, ".")
M = {"commonsenseqa": "choice", "gsm8k": "math_verify"}
DS = {"gsm8k": "GSM8K", "commonsenseqa": "CSQA"}
TYPES = {"p": "flips", "w": "writing", "o": "OCR"}
RATES = (0, 2, 5, 10)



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


def paths(ds, g, c):
    old = c in ("p0", "p10", "w10", "o10")
    pipe = (f"exp/v2llm/print_pipe/{ds}_pipe_g{g}_{c}_details.jsonl" if old or c in ("w5", "o5")
            else f"exp/nc/curve/pipe_8k/{ds}_pipe_g{g}_{c}_details.jsonl")
    dec = (f"exp/nc/g{g}/qa_qwen_8k/{ds}_pipe_ncjoint_g{g}_{c}_details.jsonl" if old
           else f"exp/nc/g{g}/qa_curve_8k/{ds}_pipe_nce_g{g}_{c}_details.jsonl")
    lora = [f"exp/phaseC/g{g}_plainnz_lora_s{s}/{'eval' if old else 'eval_curve'}/{ds}_g{g}_ascii_{c}_details.jsonl" for s in (0, 1, 2)]
    return pipe, dec, lora


def ci(d):
    s = f"{f1(d[0], True)} [{f1(d[1])}, {f1(d[2])}]"
    return s if (d[1] > 0 or d[2] < 0) else s + " n.s."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="exp/nc/ablation/curve.json")
    ap.add_argument("--gate", default="exp/nc/ablation/qgate.json")
    ap.add_argument("--reps", type=int, default=10000)
    a = ap.parse_args()
    from brltok.bootstrap import paired_ratio_ci
    from brltok.nc_qgate import SIGNALS, logistic_score, predict_threshold, route

    def diff(x, y):
        one = np.ones(len(x))
        return [round(float(v), 6) for i, v in enumerate(paired_ratio_ci(x, one, y, one, a.reps))]

    gate = json.load(open(a.gate))
    res, dev_tab = {}, {}
    for g in (1, 2):
        G = gate[f"g{g}"]
        det = G["detectors"][G["chosen"]]

        def score(X, name=G["chosen"]):
            return logistic_score(G["detectors"]["all"]["logistic"], X) if name == "all" else X[:, SIGNALS.index(name)]
        rows = [json.loads(l) for l in open(f"exp/nc/g{g}/qgate/test_features.jsonl", encoding="utf8")]
        X = np.array([[r["lm"], r["rt"], r["dis"]] for r in rows])
        judged = predict_threshold(score(X), det["threshold"], det["sign"])
        key = {(r["ds"], r["cond"], r["i"]): k for k, r in enumerate(rows)}
        for ds in M:
            for tag in TYPES:
                for rate in RATES:
                    c = "p0" if rate == 0 else f"{tag}{rate}"
                    pp, dp, lp = paths(ds, g, c)
                    if not all(os.path.exists(x) for x in [pp, dp] + lp):
                        print("missing", ds, g, c, [x for x in [pp, dp] + lp if not os.path.exists(x)], flush=True)
                        continue
                    pipe, gold = load(pp, ds)
                    dec, gd = load(dp, ds)
                    lora = [load(x, ds) for x in lp]
                    assert gd == gold and all(x[1] == gold for x in lora), (ds, g, c)
                    idx = [key[(ds, c, i)] for i in range(len(gold))]
                    jn = judged[idx]
                    changed = np.array([rows[k]["noisy"] for k in idx])
                    gated = route(jn, pipe, dec)
                    lavg = np.mean([x[0] for x in lora], axis=0)
                    miss = changed & ~jn
                    row = {"n": len(gold), "pipeline": round(float(100 * pipe.mean()), 6), "decoder": round(float(100 * dec.mean()), 6),
                           "gated": round(float(100 * gated.mean()), 6), "lora3": round(float(100 * lavg.mean()), 6),
                           "lora_seeds": [round(float(100 * x[0].mean()), 6) for x in lora],
                           "gated_minus_pipeline": diff(gated, pipe), "gated_minus_decoder": diff(gated, dec),
                           "decoder_minus_pipeline": diff(dec, pipe), "gated_minus_lora3": diff(gated, lavg),
                           "decoder_minus_lora3": diff(dec, lavg),
                           "changed": int(changed.sum()), "to_liblouis": int((~jn).sum()), "missed": int(miss.sum()),
                           "missed_pct_of_changed": round(100 * float(miss.sum()) / max(1, int(changed.sum())), 6),
                           "on_missed": {"pipeline": round(float(100 * pipe[miss].mean()), 6), "decoder": round(float(100 * dec[miss].mean()), 6)} if miss.any() else None}
                    res[f"{ds}_g{g}_{tag}_{rate}"] = row
        # dev only: other operating points of the detector
        drows = [json.loads(l) for l in open(f"exp/nc/g{g}/qgate/dev_features.jsonl", encoding="utf8")]
        dX = np.array([[r["lm"], r["rt"], r["dis"]] for r in drows])
        dy = np.array([r["noisy"] for r in drows])
        dc = np.array([r["cond"] for r in drows])
        lg = score(dX, "all")
        clean = dc == "p0"
        cands = [("as fit (reported system)", predict_threshold(score(dX), det["threshold"], det["sign"])),
                 ("any reader/liblouis disagreement (dis > 0)", dX[:, 2] > 0),
                 ("any disagreement or round-trip mismatch (dis > 0 or rt > 0)", (dX[:, 2] > 0) | (dX[:, 1] > 0))]
        for fa in (5, 10, 20, 30, 50):
            t = float(np.quantile(lg[clean], 1 - fa / 100))
            cands.append((f"logistic score > {t:.3f} (clean false alarms about {fa}%)", lg > t))
        tab = []
        for name, pred in cands:
            r = {"rule": name, "clean_false_alarm_pct": round(100 * float(pred[clean].mean()), 6)}
            for rate in (2, 5, 10):
                m = np.array([c != "p0" and int(c[1:]) == rate for c in dc]) & dy
                r[f"missed_pct_{rate}"] = round(100 * float((~pred[m]).mean()), 6)
                for tag in TYPES:
                    mt = (dc == f"{tag}{rate}") & dy
                    r[f"missed_pct_{tag}{rate}"] = round(100 * float((~pred[mt]).mean()), 6)
            tab.append(r)
        dev_tab[f"g{g}"] = tab
    res["_dev_thresholds"] = dev_tab
    res["_meta"] = {"command": "python " + " ".join(sys.argv), "reps": a.reps, "gate": a.gate, "liblouis": "3.32.0",
                    "git_commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()}
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)

    # the clean row is the same for the three noise types, so it is printed once per dataset and grade
    cells = [(ds, g, tag, rate) for ds in DS for g in (1, 2) for tag in TYPES for rate in RATES if rate or tag == "p"]

    def nm(tag, rate):
        return f"{TYPES[tag]} | {rate}%" if rate else "clean | 0%"
    print("### accuracy\n\n| Data | Gr. | Noise | Rate | Pipeline | Decoder | Gated | LoRA, 3 seeds | Noisy questions sent to liblouis |\n|---|---|---|---|---|---|---|---|---|")
    for ds, g, tag, rate in cells:
        r = res.get(f"{ds}_g{g}_{tag}_{rate}")
        if r:
            print(f"| {DS[ds]} | {g} | {nm(tag, rate)} | {f1(r['pipeline'])} | {f1(r['decoder'])} | {f1(r['gated'])} | {f1(r['lora3'])} | "
                  + (f"{f1(r['missed_pct_of_changed'])}% ({r['missed']} of {r['changed']})" if r["changed"] else "none changed") + " |")
    print("\n### intervals\n\n| Data | Gr. | Noise | Rate | Gated minus pipeline | Gated minus decoder | Decoder minus pipeline | Gated minus LoRA | Decoder minus LoRA |\n|---|---|---|---|---|---|---|---|---|")
    for ds, g, tag, rate in cells:
        r = res.get(f"{ds}_g{g}_{tag}_{rate}")
        if r:
            print(f"| {DS[ds]} | {g} | {nm(tag, rate)} | " + " | ".join(ci(r[k]) for k in ("gated_minus_pipeline", "gated_minus_decoder", "decoder_minus_pipeline", "gated_minus_lora3", "decoder_minus_lora3")) + " |")
    print("\n### accuracy of pipeline and decoder on the noisy questions the gate sent to liblouis\n\n| Data | Gr. | Noise | Rate | Questions | Pipeline | Decoder |\n|---|---|---|---|---|---|---|")
    for ds, g, tag, rate in cells:
        r = res.get(f"{ds}_g{g}_{tag}_{rate}")
        if r and r["on_missed"] and rate in (2, 5):
            print(f"| {DS[ds]} | {g} | {nm(tag, rate)} | {r['missed']} | {f1(r['on_missed']['pipeline'])} | {f1(r['on_missed']['decoder'])} |")
    for g in (1, 2):
        print(f"\n### dev only, Grade {g}: other thresholds\n\n| Rule | Clean dev questions sent to the decoder % | Missed at 2% | Missed at 5% | Missed at 10% | Missed at 2%, flips / writing / OCR |\n|---|---|---|---|---|---|")
        for r in dev_tab[f"g{g}"]:
            print(f"| {r['rule']} | {f1(r['clean_false_alarm_pct'])} | {f1(r['missed_pct_2'])} | {f1(r['missed_pct_5'])} | {f1(r['missed_pct_10'])} | {f1(r['missed_pct_p2'])} / {f1(r['missed_pct_w2'])} / {f1(r['missed_pct_o2'])} |")


if __name__ == "__main__":
    main()
