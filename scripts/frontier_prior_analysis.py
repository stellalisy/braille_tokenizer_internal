"""Photos: our decoder with the Qwen3-235B print prior against the 235B LLM correction of liblouis
(paired bootstrap, brltok/bootstrap.py), and word accuracy split by whether the label is memorized
(scripts/frontier_memo.py). CPU only.

    python scripts/frontier_prior_analysis.py --out exp/frontier/prior_analysis.json
"""
import argparse
import json
import subprocess
import sys

import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, "scripts/realimg")
from brltok.bootstrap import paired_ratio_ci, ratio_ci
from realimg_score import score

BIG = "Qwen3-235B-A22B-Instruct-2507-FP8"
PRIORS = {"q1.7b": "Qwen3-1.7B", "l8b": "Llama-3.1-8B-Instruct", "q235b": BIG}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--memo", default="exp/frontier/memo/result.json")
    ap.add_argument("--llmfix", default="exp/frontier/inputs_llmfix2/photos.json")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    memo = {}
    for x in json.load(open(a.memo))["labels"]:
        for k in x["keys"]:
            memo[k] = x["status"]
    fix = json.load(open(a.llmfix))["photos"]
    res = {}
    for g in (1, 2):
        rows = {tag: {(r["set"], r["id"]): r for r in json.load(open(f"exp/nc/g{g}/realimg/e5_{m}.json"))["rows"]}
                for tag, m in PRIORS.items()}
        fx = {(r["set"], r["id"]): r for r in fix[f"g{g}"]["rows"]}
        ids = [k for k in rows["q235b"] if k in fx and all(k in v for v in rows.values())]
        gt = {k: rows["q235b"][k]["gt"] for k in ids}
        texts = {"liblouis": {k: rows["q235b"][k]["liblouis"] for k in ids},
                 "llmfix_235b": {k: fx[k]["llmfix"] for k in ids}}
        for tag in PRIORS:
            texts[f"nc_{tag}"] = {k: rows[tag][k]["nc_joint_ocr0.1"] for k in ids}
        sc = {n: np.array([score(t[k], gt[k])[:2] for k in ids], float) for n, t in texts.items()}
        out = {"n_images": len(ids), "label_words": int(sc["liblouis"][:, 1].sum())}
        out["word_acc_ci"] = {n: [round(v, 2) for v in ratio_ci(s[:, 0], s[:, 1])] for n, s in sc.items()}
        for n in ("nc_q235b", "nc_q1.7b", "nc_l8b"):
            b = sc["llmfix_235b"]
            out[f"{n}_minus_llmfix_235b"] = [round(v, 3) for v in paired_ratio_ci(sc[n][:, 0], sc[n][:, 1], b[:, 0], b[:, 1])]
        out["nc_q235b_minus_nc_q1.7b"] = [round(v, 3) for v in paired_ratio_ci(
            sc["nc_q235b"][:, 0], sc["nc_q235b"][:, 1], sc["nc_q1.7b"][:, 0], sc["nc_q1.7b"][:, 1])]
        st = np.array([memo.get(f"g{g}|{s}|{i}", "missing") for s, i in ids])
        split = {}
        for status in ("memorized", "novel", "too_short"):
            mask = st == status
            split[status] = {"images": int(mask.sum()), "label_words": int(sc["liblouis"][mask, 1].sum()),
                             **{n: round(100 * s[mask, 0].sum() / max(1, s[mask, 1].sum()), 1) for n, s in sc.items()}}
        out["by_memorization"] = split
        res[f"g{g}"] = out
        print(g, json.dumps(out), flush=True)
    res["command"] = "python " + " ".join(sys.argv)
    res["bootstrap"] = "paired percentile, 10k resamples over images, seed 0 (brltok/bootstrap.py)"
    res["git_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
