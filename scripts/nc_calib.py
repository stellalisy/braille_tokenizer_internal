"""Calibration of the noisy-channel reader's word confidences on dev (ECE, 15 equal-width bins).

Per dev word (scripts/nc_gate.py dev_features; clean, flip, writing, OCR at the dev rate), the
confidence of the chosen reading under:
  reader       softmax of the reader's log probabilities over its k candidates (pick: its top)
  reader_raw   the reader's own probability of its top reading, not renormalized
  combined     softmax of the full per-word score (likelihood + both priors, tuned "both" setting,
               per-word rescoring) over the candidates (pick: its argmax)
  combined_T   the same with a temperature fitted on the tune half (gold-candidate likelihood)
Correct means the pick equals the gold word (wrong if gold is not among the candidates).
ECE on the report half.

    python scripts/nc_calib.py --root exp/nc/g1 --dev exp/nc/g1/dev/e123_Qwen3-1.7B.json [--rows data/ncdev_qa.jsonl --tag _qa]
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--dev", required=True)
    ap.add_argument("--n-dev", type=int, default=400)
    ap.add_argument("--rows", default="data/phaseB/dev.jsonl")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    from brltok.calibration import ece, fit_temperature, softmax
    from nc_gate import dev_features

    t0 = time.time()
    feats, info = dev_features(a.root, a.dev, a.rows, a.n_dev)
    s, br, lw = info["s"], info["br"], info["lw"]

    def full(loc, B, L):
        if B is None:
            return list(loc)
        return [s * lo + br * b_ + lw * l_ for lo, b_, l_ in zip(loc, B, L)]

    tune_scores, tune_gold = [], []
    for W in feats.values():
        for tune, gd, td, margin, gi, loc, B, L, rd, *_ in W:
            if tune:
                tune_scores.append(full(loc, B, L))
                tune_gold.append(gi)
    T = fit_temperature(tune_scores, tune_gold)
    res = {}
    for prof, W in feats.items():
        conf = {k: [] for k in ("reader", "reader_raw", "combined", "combined_T")}
        corr = {k: [] for k in conf}
        for tune, gd, td, margin, gi, loc, B, L, rd, *_ in W:
            if tune:
                continue
            pr = softmax(rd)
            conf["reader"].append(pr[0]); corr["reader"].append(gi == 0)
            conf["reader_raw"].append(math.exp(rd[0])); corr["reader_raw"].append(gi == 0)
            sc = full(loc, B, L)
            j = int(np.argmax(sc))
            conf["combined"].append(softmax(sc)[j]); corr["combined"].append(gi == j)
            conf["combined_T"].append(softmax(sc, T)[j]); corr["combined_T"].append(gi == j)
        res[prof] = {}
        for k in conf:
            e, table = ece(conf[k], corr[k])
            res[prof][k] = {"ece": round(e, 2), "accuracy": round(100 * float(np.mean(corr[k])), 2),
                            "mean_conf": round(100 * float(np.mean(conf[k])), 2), "bins": table}
        print(prof, {k: (v["ece"], v["accuracy"], v["mean_conf"]) for k, v in res[prof].items()}, flush=True)
    print("temperature", T, flush=True)
    out = f"{a.root}/dev/calib{a.tag}_{info['llm'].split('/')[-1]}.json"
    json.dump({"results": res, "temperature": T, "rows": a.rows, "config": info["cfg"], "weights": info["weights"],
               "n_sentences": info["n_sentences"], "rate": info["rate"], "bins": 15,
               "command": "python " + " ".join(sys.argv),
               "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
               "slurm_job": os.environ.get("SLURM_JOB_ID"), "seconds": round(time.time() - t0)},
              open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
