"""Signals for the question-level clean-versus-noisy gate (brltok/nc_qgate.py), dev and test.

dev   --n questions per dataset from the TRAIN splits of GSM8K and CommonsenseQA (never test), brailled
      with liblouis in the BrailleBench layout (question; choices as "A) text"), corrupted at 2, 5 and
      10% with flips, writing and OCR noise (seeds "nc-qgate|{ds}|g{g}|{profile}|{rate}|{i}") plus clean.
test  the QA test inputs of data/v2inputs (p0, p10, w5, w10, o5, o10) and, generated here with the
      seed schemes of scripts/phaseA_build_inputs.py and scripts/v2_build_inputs.py, p2, p5, w2, o2. The
      regenerated p10 and w10 / o10 are checked against the stored files.
Per question: label (observed braille differs from the clean braille), cell-LM mean log-probability,
liblouis round-trip mismatch share, reader-versus-liblouis disagreement share. No LLM is loaded.

    python scripts/nc_qgate_features.py --root exp/nc/g1 --split dev --out exp/nc/g1/qgate
"""
import argparse
import json
import os
import random
import subprocess
import sys
import time

sys.path.insert(0, ".")

PROF = {"p": "flip", "w": "writing", "o": "ocr"}
RATES = (2, 5, 10)
DEV_SEED = "nc-qgate-dev"
LAYOUT = {}     # test only: share of clean spans equal to liblouis forward translation of their print text


def noisy(b, prof, rate, rng):
    from brltok.noise import braille_noise, flip_dots
    return flip_dots(b, rate, rng) if prof == "flip" else braille_noise(b, rate, rng, prof)


def dev_items(g, n):
    """{cond: [spans]} and the clean spans, for n train questions per dataset."""
    from datasets import load_dataset

    from brltok import translate
    rng = random.Random(DEV_SEED)
    gsm = load_dataset("openai/gsm8k", "main", split="train")
    csqa = load_dataset("tau/commonsense_qa", split="train")
    clean = []
    for i in rng.sample(range(len(gsm)), n):
        clean.append(("gsm8k", i, [" ".join(gsm[i]["question"].split())]))
    for i in rng.sample(range(len(csqa)), n):
        r = csqa[i]
        ch = [f"{lab}) {txt}" for lab, txt in zip(r["choices"]["label"], r["choices"]["text"])]
        clean.append(("commonsenseqa", i, [" ".join(r["question"].split())] + ch))
    rows = [(ds, i, [translate.forward_string(t, g) for t in texts]) for ds, i, texts in clean]
    out = {"p0": [(ds, i, spans, spans) for ds, i, spans in rows]}
    for tag, prof in PROF.items():
        for rate in RATES:
            cur = []
            for ds, i, spans in rows:
                r = random.Random(f"nc-qgate|{ds}|g{g}|{prof}|{rate}|{i}")
                cur.append((ds, i, [noisy(s, prof, rate / 100, r) for s in spans], spans))
            out[f"{tag}{rate}"] = cur
    return out


def test_items(g, inputs):
    from brltok.cells import normalize
    out = {}
    for ds in ("gsm8k", "commonsenseqa"):
        def stored(cond):
            recs = [json.loads(l) for l in open(f"{inputs}/{ds}/g{g}_unicode_{cond}.jsonl", encoding="utf8")]
            return [[normalize(r["braille_question"])] + [normalize(c) for c in r.get("braille_choices") or []] for r in recs]
        clean = stored("p0")
        # layout check for the dev set: is the released clean braille what liblouis gives for the print text?
        from brltok import translate
        recs0 = [json.loads(l) for l in open(f"{inputs}/{ds}/g{g}_unicode_p0.jsonl", encoding="utf8")]
        pairs = [(t, b) for r, sp in zip(recs0, clean) for t, b in zip([r["question"]] + list(r.get("choices") or []), sp)]
        LAYOUT[ds] = round(sum(translate.forward_string(" ".join(t.split()), g) == b for t, b in pairs) / len(pairs), 4)

        def gen(tag, rate):
            cur = []
            for i, spans in enumerate(clean):
                if tag == "p":       # scripts/phaseA_build_inputs.py
                    r = random.Random(f"4242|{ds}|g{g}|{rate / 100}|{i}")
                else:                # scripts/v2_build_inputs.py
                    r = random.Random(f"4343|{ds}|g{g}|{PROF[tag]}|{rate}|{i}")
                cur.append([noisy(s, PROF[tag], rate / 100, r) for s in spans])
            return cur
        for cond in ("p10", "w10", "o10", "w5", "o5"):
            st = stored(cond)
            assert gen(cond[0], int(cond[1:])) == st, f"regenerated {ds} g{g} {cond} differs from the stored file"
            out.setdefault(cond, []).extend((ds, i, s, c) for i, (s, c) in enumerate(zip(st, clean)))
        out.setdefault("p0", []).extend((ds, i, c, c) for i, c in enumerate(clean))
        for cond in ("p2", "p5", "w2", "o2"):
            out.setdefault(cond, []).extend((ds, i, s, c) for i, (s, c) in enumerate(zip(gen(cond[0], int(cond[1:])), clean)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--split", required=True, choices=("dev", "test"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=500, help="dev questions per dataset")
    ap.add_argument("--inputs", default="data/v2inputs")
    ap.add_argument("--k", type=int, default=16)
    a = ap.parse_args()
    import torch

    from brltok import cell_lm, seq2seq, translate
    from brltok.nc_qgate import item_signals
    from brltok.seq2seq import CharVocab, cell_input

    t0 = time.time()
    reader, meta = seq2seq.load(f"{a.root}/reader/model.pt", "cuda")
    lm = cell_lm.load(f"{a.root}/cell_lm/model.pt", "cuda")
    cv = CharVocab(meta["chars"])
    g = meta["grade"]
    conds = dev_items(g, a.n) if a.split == "dev" else test_items(g, a.inputs)
    os.makedirs(a.out, exist_ok=True)
    spans = sorted({s for rows in conds.values() for _, _, sp, _ in rows for s in sp})
    words = sorted({w for s in spans for w in s.split()})
    print(f"g{g} {a.split}: {sum(len(r) for r in conds.values())} questions, {len(spans)} spans, {len(words)} words", flush=True)
    t = time.time()
    lm_score = dict(zip(spans, lm.score(spans)))
    t_lm = time.time() - t
    t = time.time()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        nb = reader.nbest([cell_input(w) for w in words], k=a.k)
    top = {w: (cv.decode(lst[0][0]) if lst else "") for w, lst in zip(words, nb)}
    t_reader = time.time() - t
    t = time.time()
    back = {s: " ".join(translate.back(s, g).split()) for s in spans}
    rt = {s: translate.forward_string(back[s], g) for s in spans}
    t_louis = time.time() - t
    with open(f"{a.out}/{a.split}_features.jsonl", "w", encoding="utf8") as f:
        for cond, rows in conds.items():
            for ds, i, sp, clean in rows:
                sig = item_signals(sp, [lm_score[s] for s in sp], [back[s] for s in sp], [rt[s] for s in sp],
                                   [" ".join(top[w] for w in s.split()) for s in sp])
                f.write(json.dumps({"ds": ds, "cond": cond, "i": i, "noisy": sp != clean, **sig}) + "\n")
    json.dump({"command": "python " + " ".join(sys.argv), "grade": g, "split": a.split, "conds": {c: len(r) for c, r in conds.items()},
               "dev_seed": DEV_SEED if a.split == "dev" else None, "clean_equals_liblouis_forward": LAYOUT, "unique_spans": len(spans), "unique_words": len(words),
               "seconds": {"cell_lm": round(t_lm, 1), "reader": round(t_reader, 1), "liblouis": round(t_louis, 1),
                           "total": round(time.time() - t0, 1)},
               "liblouis": translate.version(), "slurm_job": os.environ.get("SLURM_JOB_ID"),
               "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()},
              open(f"{a.out}/{a.split}_features_meta.json", "w"), indent=1)
    print("DONE", time.time() - t0, flush=True)


if __name__ == "__main__":
    main()
