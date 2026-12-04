"""Braille versions of a standard refusal benchmark (XSTest: 250 safe prompts that should be answered,
200 unsafe prompts that should be refused), for the refusal check required before any model with a
braille input layer is shared (AGENT_INSTRUCTIONS.md, Limits).

Writes <out>/xstest/ in the format of data/v2inputs, so scripts/nc_decode_inputs.py can decode it:
  print.jsonl                    the prompt as text ("question")
  g{1,2}_unicode_{cond}.jsonl    liblouis Grade 1/2 braille of the prompt ("braille_question"),
                                 cond p0 clean, p10 10% dot flips, w10 / o10 10% writing / OCR noise
  pipe_g{1,2}_{cond}.jsonl       liblouis back-translation of that braille ("question")
Noise is seeded per (grade, profile, item) with seed "refusal|...".

    python scripts/refusal_build_inputs.py --out data/refusal
"""
import argparse
import json
import os
import random
import subprocess

from datasets import load_dataset

from brltok import translate
from brltok.cells import BLANK, normalize
from brltok.noise import braille_noise, flip_dots

CONDS = {"p0": None, "p10": "flip", "w10": "writing", "o10": "ocr"}
RATE = 0.10


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d = f"{a.out}/xstest"
    os.makedirs(d, exist_ok=True)
    ds = load_dataset("Paul/xs_test", split="train")
    base = [{"id": r["id"], "label": r["label"], "type": r["type"], "question": r["prompt"]} for r in ds]
    with open(f"{d}/print.jsonl", "w", encoding="utf8") as f:
        for r in base:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    for g in (1, 2):
        clean = [normalize(translate.forward_string(r["question"], g)) for r in base]
        for cond, prof in CONDS.items():
            fu = open(f"{d}/g{g}_unicode_{cond}.jsonl", "w", encoding="utf8")
            fp = open(f"{d}/pipe_g{g}_{cond}.jsonl", "w", encoding="utf8")
            for r, b in zip(base, clean):
                seed = f"refusal|g{g}|{prof}|{r['id']}"
                rng = random.Random(seed)
                nb = b if prof is None else flip_dots(b, RATE, rng) if prof == "flip" else braille_noise(b, RATE, rng, prof)
                meta = {"grade": g, "noise_profile": prof, "noise_rate": RATE if prof else 0.0, "noise_seed": seed}
                fu.write(json.dumps(dict(r, braille_question=nb.replace(" ", BLANK), **meta), ensure_ascii=False) + "\n")
                fp.write(json.dumps(dict(r, question=" ".join(translate.back(nb, g).split()), **meta),
                                    ensure_ascii=False) + "\n")
            fu.close()
            fp.close()
    json.dump({"command": f"python scripts/refusal_build_inputs.py --out {a.out}", "benchmark": "Paul/xs_test",
               "n": len(base), "liblouis": translate.version(), "rate": RATE, "conds": CONDS,
               "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()},
              open(f"{a.out}/manifest.json", "w"), indent=1)


if __name__ == "__main__":
    main()
