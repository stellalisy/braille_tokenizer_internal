"""Test inputs at 2% and 5% noise for the noise-rate curve (docs/reports/decoder_ablation.md).

One --inputs directory with, per dataset and grade, for flips (p), writing (w) and OCR (o) noise at 2 and 5%:
  g{g}_unicode_{c}   noisy braille for the decoder   pipe_g{g}_{c}   its liblouis back-translation
  g{g}_ascii_{c}     the same braille as Braille ASCII for the plain LoRA
Existing files are linked: flips from data/phaseA (unicode, ascii, pipe), 5% writing and OCR from
data/v2inputs (unicode, pipe). New: 2% writing and OCR (unicode, pipe), built with the code and seed scheme
of scripts/v2_build_inputs.py, and the ASCII form of all writing and OCR conditions (the conversion of
scripts/phasec_noise_inputs.py). Checks: the same code at 5% reproduces the stored v2inputs records
exactly, and every braille file equals, span for span, the items the gate features were computed on
(scripts/nc_qgate_features.py test_items).

    python scripts/nc_curve_inputs.py --bb $BRL_SCRATCH/ext/braillebench --out data/curve_inputs
"""
import argparse
import json
import os
import random
import subprocess
import sys

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")
SEED = 4343
PROFILES = {"w": "writing", "o": "ocr"}
CONDS = ("p2", "p5", "w2", "w5", "o2", "o5")


def v2_records(uni, asc_recs, ds, g, prof, p):
    """Records of scripts/v2_build_inputs.py for one dataset, grade, profile and rate (percent)."""
    from brltok import translate
    from brltok.cells import BLANK, normalize
    from brltok.noise import braille_noise
    ru_all, rp_all = [], []
    for i, (u, s) in enumerate(zip(uni, asc_recs)):
        seed = f"{SEED}|{ds}|g{g}|{prof}|{p}|{i}"
        rng = random.Random(seed)
        q = braille_noise(normalize(u["braille_question"]), p / 100, rng, prof)
        ch = [braille_noise(normalize(c), p / 100, rng, prof) for c in u.get("braille_choices") or []]
        meta = {"noise_rate": p / 100, "noise_profile": prof, "noise_seed": seed, "grade": g}
        ru = dict(u, braille_question=q.replace(" ", BLANK), **meta)
        rp = dict(s, **meta)
        rp["question"] = " ".join(translate.back(q, g).split())
        rp["source_question"] = s.get("clean_question") or s["question"]
        if ch:
            ru["braille_choices"] = [c.replace(" ", BLANK) for c in ch]
            rp["choices"] = [" ".join(translate.back(c, g).split()) for c in ch]
        ru_all.append(ru)
        rp_all.append(rp)
    return ru_all, rp_all


def load(path):
    return [json.loads(l) for l in open(path, encoding="utf8")]


def dump(path, rows):
    with open(path, "w", encoding="utf8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def link(src, dst):
    assert os.path.exists(src), src
    if not os.path.lexists(dst):
        os.symlink(os.path.abspath(src), dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bb", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--phaseA", default="data/phaseA")
    ap.add_argument("--v2", default="data/v2inputs")
    a = ap.parse_args()
    from brltok import translate
    from brltok.cells import normalize
    from nc_qgate_features import test_items
    from phasec_noise_inputs import asc

    counts, checks = {}, {"v2_code_reproduces_stored_5pct": 0, "files_equal_gate_items": 0}
    gate = {g: test_items(g, a.v2) for g in (1, 2)}
    for ds in ("gsm8k", "commonsenseqa"):
        d = f"{a.out}/{ds}"
        os.makedirs(d, exist_ok=True)
        link(f"{a.v2}/{ds}/print.jsonl", f"{d}/print.jsonl")
        asc_recs = load(f"{a.bb}/data/braille/{ds}/grade1/ascii.jsonl")
        for g in (1, 2):
            uni = load(f"{a.bb}/data/braille/{ds}/grade{g}/unicode.jsonl")
            for p in (2, 5):
                for kind in (f"g{g}_unicode_p{p}", f"g{g}_ascii_p{p}", f"pipe_g{g}_p{p}"):
                    link(f"{a.phaseA}/{ds}/{kind}.jsonl", f"{d}/{kind}.jsonl")
            for tag, prof in PROFILES.items():
                ru5, rp5 = v2_records(uni, asc_recs, ds, g, prof, 5)       # the stored 5% files, as a check of this code
                assert ru5 == load(f"{a.v2}/{ds}/g{g}_unicode_{tag}5.jsonl"), (ds, g, tag)
                assert rp5 == load(f"{a.v2}/{ds}/pipe_g{g}_{tag}5.jsonl"), (ds, g, tag)
                checks["v2_code_reproduces_stored_5pct"] += 2
                for kind in (f"g{g}_unicode_{tag}5", f"pipe_g{g}_{tag}5"):
                    link(f"{a.v2}/{ds}/{kind}.jsonl", f"{d}/{kind}.jsonl")
                ru2, rp2 = v2_records(uni, asc_recs, ds, g, prof, 2)
                dump(f"{d}/g{g}_unicode_{tag}2.jsonl", ru2)
                dump(f"{d}/pipe_g{g}_{tag}2.jsonl", rp2)
                counts[f"{ds}/g{g}_unicode_{tag}2"] = counts[f"{ds}/pipe_g{g}_{tag}2"] = len(ru2)
                for p in (2, 5):
                    rows = []
                    for r in load(f"{d}/g{g}_unicode_{tag}{p}.jsonl"):
                        r = dict(r, braille_question=asc(r["braille_question"]))
                        for k in ("braille_choices", "braille_golden_answers"):
                            if k in r:
                                r[k] = [asc(x) for x in r[k]]
                        rows.append(r)
                    dump(f"{d}/g{g}_ascii_{tag}{p}.jsonl", rows)
                    counts[f"{ds}/g{g}_ascii_{tag}{p}"] = len(rows)
            for c in CONDS:      # the decoder reads exactly the questions the gate judged
                recs = load(f"{d}/g{g}_unicode_{c}.jsonl")
                mine = [[normalize(r["braille_question"])] + [normalize(x) for x in r.get("braille_choices") or []] for r in recs]
                theirs = [sp for dsn, _, sp, _ in gate[g][c] if dsn == ds]
                assert mine == theirs, (ds, g, c)
                # and the pipeline and LoRA files hold the same items in the same order
                pipe, ascii_ = load(f"{d}/pipe_g{g}_{c}.jsonl"), load(f"{d}/g{g}_ascii_{c}.jsonl")
                assert len(pipe) == len(ascii_) == len(recs)
                assert all(x.get("noise_seed") == r.get("noise_seed") for x, r in zip(pipe, recs)), (ds, g, c)
                assert all(x.get("noise_seed") == r.get("noise_seed") for x, r in zip(ascii_, recs)), (ds, g, c)
                checks["files_equal_gate_items"] += 1
            print(ds, g, "ok", flush=True)
    json.dump({"command": "python " + " ".join(sys.argv), "counts": counts, "checks": checks, "seed": SEED,
               "liblouis": translate.version(),
               "braillebench_commit": subprocess.check_output(["git", "-C", a.bb, "rev-parse", "HEAD"], text=True).strip(),
               "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()},
              open(f"{a.out}/manifest.json", "w"), indent=1)
    print(checks)


if __name__ == "__main__":
    main()
