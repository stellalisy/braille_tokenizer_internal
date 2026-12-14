"""Fit the question-level clean-versus-noisy gate on dev and evaluate it on test
(brltok/nc_qgate.py, features from scripts/nc_qgate_features.py; docs/reports/decoder_ablation.md).

Per grade. Detectors: one threshold on each signal (lm, rt, dis) and a logistic combination of the
three, each fit on the dev questions (clean plus 2, 5, 10% flips, writing and OCR noise) to maximise
balanced accuracy for "the question's braille differs from its clean braille". The detector with the
highest dev balanced accuracy is the gate (ties: the earlier in the order rt, dis, lm, all).
Test: detection per condition; end-to-end accuracy of rules-if-judged-clean, decoder otherwise, from the
existing per-item answers (Qwen3-1.7B, 8192 tokens), with paired bootstrap intervals against
pipeline-only and decoder-only (10,000 resamples, seed 0).

    python scripts/nc_qgate.py --out exp/nc/ablation/qgate.json
"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, ".")
M = {"commonsenseqa": "choice", "gsm8k": "math_verify"}
ORDER = ("rt", "dis", "lm", "all")
QA_CONDS = ("p0", "p10", "w10", "o10")


def feats(path):
    rows = [json.loads(l) for l in open(path, encoding="utf8")]
    return rows, np.array([[r["lm"], r["rt"], r["dis"]] for r in rows]), np.array([r["noisy"] for r in rows], bool)


def load(path, ds):
    rows = [json.loads(l) for l in open(path, encoding="utf8")]
    return np.array([float(r["metrics"][M[ds]]) for r in rows]), [r["gold"] for r in rows]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="exp/nc/ablation/qgate.json")
    ap.add_argument("--reps", type=int, default=10000)
    a = ap.parse_args()
    from brltok.bootstrap import paired_ratio_ci
    from brltok.nc_qgate import (SIGNALS, balanced_accuracy, fit_logistic, fit_threshold, logistic_score,
                                 predict_threshold, route)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)

    def diff(x, y):
        one = np.ones(len(x))
        return [round(float(v), 3 if i == 3 else 2) for i, v in enumerate(paired_ratio_ci(x, one, y, one, a.reps))]

    res = {}
    for g in (1, 2):
        d = f"exp/nc/g{g}/qgate"
        drows, dX, dy = feats(f"{d}/dev_features.jsonl")
        trows, tX, ty = feats(f"{d}/test_features.jsonl")
        dets = {}
        for j, name in enumerate(SIGNALS):
            t, s, acc = fit_threshold(dX[:, j], dy)
            dets[name] = {"threshold": t, "sign": s, "dev_balanced_accuracy": round(100 * acc, 2)}
        lg = fit_logistic(dX, dy)
        t, s, acc = fit_threshold(logistic_score(lg, dX), dy)
        dets["all"] = {"logistic": lg, "threshold": t, "sign": s, "dev_balanced_accuracy": round(100 * acc, 2)}

        def judge(name, X):
            v = logistic_score(lg, X) if name == "all" else X[:, SIGNALS.index(name)]
            return predict_threshold(v, dets[name]["threshold"], dets[name]["sign"])
        chosen = max(ORDER, key=lambda n: dets[n]["dev_balanced_accuracy"])   # max keeps the first on ties

        def by_cond(rows, X, y, name):
            pred = judge(name, X)
            out = {}
            for c in sorted({r["cond"] for r in rows}, key=lambda c: (c[0], int(c[1:]))):
                m = np.array([r["cond"] == c for r in rows])
                yy, pp = y[m], pred[m]
                out[c] = {"n": int(m.sum()), "truly_noisy": int(yy.sum()), "judged_noisy_pct": round(100 * pp.mean(), 2),
                          "false_negative_pct": round(100 * (~pp[yy]).mean(), 2) if yy.any() else None,
                          "false_positive_pct": round(100 * pp[~yy].mean(), 2) if (~yy).any() else None,
                          "accuracy_pct": round(100 * (pp == yy).mean(), 2),
                          "missed": int((~pp[yy]).sum()), "false_alarms": int(pp[~yy].sum())}
            return out
        for name in ORDER:
            dets[name]["dev"] = by_cond(drows, dX, dy, name)
            dets[name]["test"] = by_cond(trows, tX, ty, name)
            dets[name]["test_balanced_accuracy"] = round(100 * balanced_accuracy(judge(name, tX), ty), 2)
        # end to end, from the stored per-item answers
        e2e = {}
        pred_all = {name: judge(name, tX) for name in ORDER}
        for ds in M:
            for c in QA_CONDS:
                idx = [k for k, r in enumerate(trows) if r["cond"] == c and r["ds"] == ds]
                assert [trows[k]["i"] for k in idx] == list(range(len(idx)))
                pipe, gold = load(f"exp/v2llm/print_pipe/{ds}_pipe_g{g}_{c}_details.jsonl", ds)
                row = {"n": len(gold), "pipeline": round(float(100 * pipe.mean()), 2)}
                decs = {"full": f"exp/nc/g{g}/qa_qwen_8k/{ds}_pipe_ncjoint_g{g}_{c}_details.jsonl",
                        "c": f"exp/nc/g{g}/qa_abl_8k/{ds}_pipe_ncc_g{g}_{c}_details.jsonl"}
                for dn, path in decs.items():
                    if not os.path.exists(path):
                        continue
                    dec, gd = load(path, ds)
                    assert gd == gold and len(idx) == len(gold)
                    sub = {"decoder": round(float(100 * dec.mean()), 2), "decoder_minus_pipeline": diff(dec, pipe)}
                    for name in ORDER + ("oracle",):
                        jn = ty[idx] if name == "oracle" else pred_all[name][idx]
                        gated = route(jn, pipe, dec)
                        sub[name] = {"gated": round(float(100 * gated.mean()), 2), "to_decoder_pct": round(100 * float(np.mean(jn)), 2),
                                     "minus_pipeline": diff(gated, pipe), "minus_decoder": diff(gated, dec)}
                    row[dn] = sub
                e2e[f"{ds}_{c}"] = row
        res[f"g{g}"] = {"chosen": chosen, "detectors": dets, "end_to_end": e2e,
                        "dev_n": len(drows), "dev_noisy": int(dy.sum()), "test_n": len(trows),
                        "features_meta": {sp: json.load(open(f"{d}/{sp}_features_meta.json")) for sp in ("dev", "test")}}
        print(f"g{g} chosen {chosen}", {n: (dets[n]["dev_balanced_accuracy"], dets[n]["test_balanced_accuracy"]) for n in ORDER}, flush=True)
        print(json.dumps(dets[chosen]["test"]), flush=True)
        for k, v in e2e.items():
            print(k, v["pipeline"], {dn: (v[dn]["decoder"], v[dn][chosen]) for dn in ("full", "c") if dn in v}, flush=True)
    res["_meta"] = {"command": "python " + " ".join(sys.argv), "reps": a.reps, "liblouis": "3.32.0",
                    "git_commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()}
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
