"""Decoder at k=64 (OCR noise) minus the seed-averaged noise-trained plain LoRA; paired bootstrap.

    python scripts/k64_vs_lora_seeds.py --out exp/ci/k64_vs_lora_seeds.json
"""
import argparse, json, sys
import numpy as np
sys.path.insert(0, ".")
DS = {"gsm8k": ("math_verify", "qa_qwen_k64_gsm"), "commonsenseqa": ("choice", "qa_qwen_k64")}


def load(path, m):
    return np.array([float(json.loads(l)["metrics"][m]) for l in open(path, encoding="utf8")])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="exp/ci/k64_vs_lora_seeds.json")
    a = ap.parse_args()
    from brltok.bootstrap import paired_ratio_ci
    res = {}
    for g in (1, 2):
        for ds, (m, sub) in DS.items():
            dec = load(f"exp/nc/g{g}/{sub}/{ds}_pipe_ncjoint_g{g}_o10_details.jsonl", m)
            lo = [load(f"exp/phaseC/g{g}_plainnz_lora_s{s}/eval/{ds}_g{g}_ascii_o10_details.jsonl", m) for s in (0, 1, 2)]
            one = np.ones(len(dec))
            d = paired_ratio_ci(dec, one, np.mean(lo, axis=0), one, 10000)
            res[f"g{g}_o10_{ds}"] = {"decoder_k64": round(float(100 * dec.mean()), 2),
                                     "lora_mean": round(float(100 * np.mean(lo)), 2),
                                     "diff_lo_hi_p": [round(float(x), 3) for x in d]}
            print(f"g{g}_o10_{ds}", res[f"g{g}_o10_{ds}"], flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
