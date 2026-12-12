"""Wider candidate list for the English noisy-channel decoder: paired 95% bootstrap intervals.

QA (CommonsenseQA and GSM8K, 10% OCR noise, Qwen3-1.7B prior and answerer): k=64 against k=16 and against the
noise-trained plain LoRA. Photos: word accuracy at k=32 and k=64 against k=16 (images resampled).
10,000 resamples, seed 0.

    python scripts/english_beam_ci.py --out exp/ci/english_beam.json
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, "scripts/realimg")


def correct(path, metric="choice"):
    return np.array([float(json.loads(l)["metrics"][metric]) for l in open(path, encoding="utf8")])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="exp/ci/english_beam.json")
    a = ap.parse_args()
    from brltok.bootstrap import paired_ratio_ci, ratio_ci
    from realimg_score import score
    res = {"qa": {}, "photos": {}}
    r3 = lambda t: [round(float(x), 3) for x in t]
    for g in (1, 2):
        for ds, metric, sub in (("commonsenseqa", "choice", "qa_qwen_k64"), ("gsm8k", "math_verify", "qa_qwen_k64_gsm")):
            f = f"{ds}_pipe_ncjoint_g{g}_o10_details.jsonl"
            p64 = f"exp/nc/g{g}/{sub}/{f}"
            if not os.path.exists(p64):
                continue
            k64, k16 = correct(p64, metric), correct(f"exp/nc/g{g}/qa_qwen/{f}", metric)
            lora = correct(f"exp/phaseC/g{g}_plainnz_lora_s0/eval/{ds}_g{g}_ascii_o10_details.jsonl", metric)
            one = np.ones(len(k64))
            res["qa"][f"g{g}_o10_{ds}"] = {
                "k64": r3(ratio_ci(k64, one)), "k16": r3(ratio_ci(k16, one)), "lora": r3(ratio_ci(lora, one)),
                "k64_minus_k16": r3(paired_ratio_ci(k64, one, k16, one)),
                "k64_minus_lora": r3(paired_ratio_ci(k64, one, lora, one))}
            print(g, ds, res["qa"][f"g{g}_o10_{ds}"], flush=True)
        base = {(r["set"], r["id"]): r for r in json.load(open(f"exp/nc/g{g}/realimg/e5_Qwen3-1.7B.json"))["rows"]}
        ids = sorted(base, key=str)
        arr = lambda rows, fld: np.array([score(rows[k][fld], rows[k]["gt"])[:2] for k in ids], float)
        row = {"n_images": len(ids)}
        for fld in ("nc_joint_ocr0.1", "nc_joint"):
            b = arr(base, fld)
            row[f"k16/{fld}"] = r3(ratio_ci(b[:, 0], b[:, 1]))
            for k in (32, 64):
                p = f"exp/nc/g{g}/realimg_k{k}/e5_Qwen3-1.7B.json"
                if not os.path.exists(p):
                    continue
                w = {(r["set"], r["id"]): r for r in json.load(open(p))["rows"]}
                assert sorted(w, key=str) == ids
                if fld not in w[ids[0]]:
                    continue
                v = arr(w, fld)
                row[f"k{k}/{fld}"] = r3(ratio_ci(v[:, 0], v[:, 1]))
                row[f"k{k}_minus_k16/{fld}"] = r3(paired_ratio_ci(v[:, 0], v[:, 1], b[:, 0], b[:, 1]))
        res["photos"][f"g{g}"] = row
        print(g, row, flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
