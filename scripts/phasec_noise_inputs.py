"""Braille ASCII versions of the writing- and OCR-noise QA inputs, for the plain LoRA baseline.

data/v2inputs holds the noisy test braille the noisy-channel decoder reads (Unicode; 10% writing and
OCR noise, seeds in each record). This writes the same noisy braille as Braille ASCII in the Phase A
ascii form (scripts/phaseA_build_inputs.py: brltok.cells.to_ascii, then @[\\]^ as `{|}~), so the plain
LoRA models answer the very inputs the decoder is scored on. print and the dot-flip ascii conditions
are linked from data/phaseA.

    python scripts/phasec_noise_inputs.py --out data/phaseC_inputs
"""
import argparse
import json
import os
import subprocess
import sys

sys.path.insert(0, ".")
from brltok.cells import normalize, to_ascii

_BRF_LOWER = str.maketrans("@[\\]^", "`{|}~")


def asc(u: str) -> str:
    b = "".join(chr(0x2800 + ((ord(c) - 0x2800) & 63)) if 0x2800 <= ord(c) <= 0x28FF else c for c in normalize(u))
    return to_ascii(b).translate(_BRF_LOWER)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/v2inputs")
    ap.add_argument("--phaseA", default="data/phaseA")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    n = {}
    for ds in ("gsm8k", "commonsenseqa"):
        os.makedirs(f"{a.out}/{ds}", exist_ok=True)
        for name in ["print.jsonl"] + [f"g{g}_ascii_{p}.jsonl" for g in (1, 2) for p in ("p0", "p10")]:
            dst = f"{a.out}/{ds}/{name}"
            if not os.path.lexists(dst):
                os.symlink(os.path.abspath(f"{a.phaseA}/{ds}/{name}"), dst)
        for g in (1, 2):
            for cond in ("w10", "o10"):
                rows = [json.loads(l) for l in open(f"{a.src}/{ds}/g{g}_unicode_{cond}.jsonl", encoding="utf8")]
                with open(f"{a.out}/{ds}/g{g}_ascii_{cond}.jsonl", "w", encoding="utf8") as f:
                    for r in rows:
                        r = dict(r, braille_question=asc(r["braille_question"]))
                        for k in ("braille_choices", "braille_golden_answers"):
                            if k in r:
                                r[k] = [asc(x) for x in r[k]]
                        f.write(json.dumps(r, ensure_ascii=False) + "\n")
                n[f"{ds}/g{g}_ascii_{cond}"] = len(rows)
    json.dump({"command": "python " + " ".join(sys.argv), "n": n, "source": a.src,
               "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()},
              open(f"{a.out}/manifest.json", "w"), indent=1)
    print(n)


if __name__ == "__main__":
    main()
