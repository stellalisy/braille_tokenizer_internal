"""QA-domain dev sentences for tuning the noisy-channel decoder (NOTES, revision 3 gate).

The phaseB dev sentences have few numbers, and none like GSM8K's quantities, so they cannot show the
priors overriding correct numbers. This samples questions from the TRAIN splits of GSM8K and
CommonsenseQA (never test), brailles them with liblouis, and writes records in the phaseB dev format
({source, text, g1, g2}) for scripts/nc_gate.py --rows.

    python scripts/nc_qa_dev.py --out data/ncdev_qa.jsonl
"""
import argparse
import json
import random
import subprocess

from datasets import load_dataset

from brltok import translate
from brltok.cells import normalize

SEED = "nc-qadev"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=200, help="questions per dataset")
    a = ap.parse_args()
    rng = random.Random(SEED)
    srcs = {"gsm8k": [r["question"] for r in load_dataset("openai/gsm8k", "main", split="train")],
            "commonsenseqa": [r["question"] for r in load_dataset("tau/commonsense_qa", split="train")]}
    picks = [(name, i) for name, qs in srcs.items() for i in rng.sample(range(len(qs)), a.n)]
    rng.shuffle(picks)   # mix the datasets so both halves (tune, report) of nc_gate hold both
    n = 0
    with open(a.out, "w", encoding="utf8") as f:
        for name, i in picks:
            qs = srcs[name]
            text = " ".join(qs[i].split())
            rec = {"source": f"{name}/train/{i}", "text": text,
                   "g1": normalize(translate.forward_string(text, 1)),
                   "g2": normalize(translate.forward_string(text, 2))}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1
    json.dump({"command": f"python scripts/nc_qa_dev.py --out {a.out} --n {a.n}", "seed": SEED, "n": n,
               "liblouis": translate.version(),
               "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()},
              open(a.out.replace(".jsonl", "_manifest.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
