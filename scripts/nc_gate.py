"""Which words should the priors be allowed to change? Tuned on dev, with a clean condition.

On the QA test inputs the "both" setting rewrites some correct clean words, many of them numbers
(NOTES, revision 3 G1 QA). This script takes the tuned "both" setting of <dev json> and compares,
per-word rescoring on the dev sentences of scripts/nc_dev.py plus the same sentences without noise:
  digit rule:  all      every word rescored with both priors (current)
               no-llm   words whose top reading has a digit use the braille prior but not the LLM
               keep     words whose top reading has a digit keep the reader's top reading
  margin gate: rescore only if reader log P(top) - log P(second) < m  (m = inf: no gate)
  digit gate:  dgate|md|ld  only digit words gated (margin < md), with LLM weight ld * llm
  mask:        words with a digit in any candidate use the print prior with digit runs masked
Chosen on the tune half by the mean over clean, flip, writing, OCR; reported on the report half,
for all words and for words with a digit.

    python scripts/nc_gate.py --root exp/nc/g1 --dev exp/nc/g1/dev/e123_Qwen3-1.7B.json
"""
import argparse
import copy
import json
import math
import os
import random
import re
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")

MARGINS = (0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, math.inf)
DIGIT_RULES = ("all", "no-llm", "keep")
DIGIT_LLM = (0.0, 0.25, 0.5, 1.0)       # LLM weight multiplier for digit words (dgate rows)
DIGIT = re.compile(r"\d")
DIGIT_RUN = re.compile(r"\d+")


def dev_features(root, dev_path, rows_path, n_dev=400):
    """Per condition (clean, flip, writing, ocr), per dev word: (in tune half, gold has digit, top has digit,
    reader margin top1 - top2, gold index or -1, local score per candidate, B per candidate or None,
    L per candidate or None, reader log P per candidate, L with digit runs masked or None, any candidate has a
    digit). Also returns the tuned "both" setting."""
    from brltok.cells import normalize
    from brltok.channel import Channel
    from brltok.nc_decode import context_scores, top_picks
    from brltok.nc_pipeline import LLMScorer, Pipeline, use_channel
    from brltok.noise import braille_noise, flip_dots
    from brltok.vocab_encoder import span_words
    from nc_dev import likelihoods

    t0 = time.time()
    dev = json.load(open(dev_path))
    cfg = dev["best"]["both"]
    key, r, p, ch = likelihoods()[cfg.split("|")[0]]
    wt = dev["table"][cfg]["weights"]
    s, br, lw = wt["s"], wt["br"], wt["llm"]
    pipe = Pipeline(root, k=dev["k"], tau=dev["tau"])
    g = pipe.grade
    llm = LLMScorer(dev["llm"], dev["llm_revision"], 0.5 if "Llama" in dev["llm"] else 0.35)
    rows = []
    for line in open(rows_path, encoding="utf8"):
        x = json.loads(line)
        b = normalize(x[f"g{g}"])
        if len(span_words(b)) == len(x["text"].split()):
            rows.append((b, x["text"].split()))
        if len(rows) >= n_dev:
            break
    half = len(rows) // 2
    rate = dev["rate"]
    feats = {}
    for prof in ("clean", "flip", "writing", "ocr"):
        items = []
        for i, (b, _) in enumerate(rows):
            rng = random.Random(f"nc-dev|{prof}|{i}")
            nb = b if prof == "clean" else flip_dots(b, rate, rng) if prof == "flip" else braille_noise(b, rate, rng, prof)
            items.append([nb])
        built = pipe.build(items, {key: Channel("mix", float(key[3:]))} if key else {})
        if key:
            use_channel(built, key)
        ctx = context_scores(built, top_picks(built), pipe.braille_score, llm)
        # print prior with every digit run masked: the LLM judges a number's form, not its value
        masked = copy.deepcopy(built)
        for item in masked:
            for w in item[0]:
                for c in w.cands:
                    c.y = DIGIT_RUN.sub("7", c.y)
        ctx_m = context_scores(masked, top_picks(masked), None, llm)
        W = []   # see docstring
        for ii, (item, (_, gw)) in enumerate(zip(built, rows)):
            for wi, (w, gword) in enumerate(zip(item[0], gw)):
                ys = [c.y for c in w.cands]
                cs = ctx[ii][0][wi]
                cm = ctx_m[ii][0][wi]
                loc = [r * c.reader - p * c.wordprior + (ch * c.chain if ch else 0.0) for c in w.cands]
                margin = w.cands[0].reader - w.cands[1].reader if len(ys) > 1 else math.inf
                W.append((ii < half, bool(DIGIT.search(gword)), bool(DIGIT.search(ys[0])), margin,
                          ys.index(gword) if gword in ys else -1, loc,
                          [x[0] for x in cs] if cs else None, [x[1] for x in cs] if cs else None, [c.reader for c in w.cands],
                          [x[1] for x in cm] if cm else None, any(DIGIT.search(y) for y in ys)))
        feats[prof] = W
        print(prof, len(W), "words", f"{time.time() - t0:.0f}s", flush=True)
    return feats, dict(cfg=cfg, weights=wt, s=s, br=br, lw=lw, n_sentences=len(rows), rate=rate, llm=dev["llm"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--dev", required=True)
    ap.add_argument("--n-dev", type=int, default=400)
    ap.add_argument("--rows", default="data/phaseB/dev.jsonl", help="dev sentences ({text, g1, g2} per line)")
    ap.add_argument("--tag", default="", help="suffix of the output file")
    a = ap.parse_args()
    t0 = time.time()
    feats, info = dev_features(a.root, a.dev, a.rows, a.n_dev)
    cfg, wt, s, br, lw, rate = info["cfg"], info["weights"], info["s"], info["br"], info["lw"], info["rate"]
    dev = {"llm": info["llm"]}
    rows = range(info["n_sentences"])

    def acc(prof, rule, m, part, digits_only=False, md=math.inf, ld=1.0, mask=False):
        """md, ld: words whose top reading has a digit are rescored only if margin < md, with LLM weight ld * llm."""
        ok = n = 0
        for tune, gd, td, margin, gi, loc, B, L, rd, Lm, anyd in feats[prof]:
            if tune != (part == "tune") or (digits_only and not gd):
                continue
            n += 1
            if B is None or margin >= m or (td and (rule == "keep" or margin >= md)):
                j = 0
            else:
                lwd = 0.0 if (td and rule == "no-llm") else lw * ld if td else lw
                if mask and anyd and Lm is not None:
                    L = Lm
                sc = [s * lo + br * b_ + lwd * l_ for lo, b_, l_ in zip(loc, B, L)]
                j = int(np.argmax(sc))
            ok += j == gi
        return 100 * ok / max(1, n), n

    table = {}
    for rule in DIGIT_RULES:
        for m in MARGINS:
            tune = {pf: acc(pf, rule, m, "tune")[0] for pf in feats}
            rep = {pf: round(acc(pf, rule, m, "report")[0], 2) for pf in feats}
            dig = {pf: round(acc(pf, rule, m, "report", True)[0], 2) for pf in feats}
            table[f"{rule}|{m}"] = {"tune_mean": round(float(np.mean(list(tune.values()))), 3), "report": rep,
                                    "report_mean": round(float(np.mean(list(rep.values()))), 2),
                                    "report_digit_words": dig}
    for md in MARGINS:
        for ld in DIGIT_LLM:
            kw = dict(md=md, ld=ld)
            tune = {pf: acc(pf, "all", math.inf, "tune", **kw)[0] for pf in feats}
            rep = {pf: round(acc(pf, "all", math.inf, "report", **kw)[0], 2) for pf in feats}
            dig = {pf: round(acc(pf, "all", math.inf, "report", True, **kw)[0], 2) for pf in feats}
            table[f"dgate|{md}|{ld}"] = {"tune_mean": round(float(np.mean(list(tune.values()))), 3), "report": rep,
                                         "report_mean": round(float(np.mean(list(rep.values()))), 2),
                                         "report_digit_words": dig}
    for m in MARGINS:
        kw = dict(mask=True)
        tune = {pf: acc(pf, "all", m, "tune", **kw)[0] for pf in feats}
        rep = {pf: round(acc(pf, "all", m, "report", **kw)[0], 2) for pf in feats}
        dig = {pf: round(acc(pf, "all", m, "report", True, **kw)[0], 2) for pf in feats}
        table[f"mask|{m}"] = {"tune_mean": round(float(np.mean(list(tune.values()))), 3), "report": rep,
                              "report_mean": round(float(np.mean(list(rep.values()))), 2), "report_digit_words": dig}
    best = max(table, key=lambda k: table[k]["tune_mean"])
    for k_, v in table.items():
        print(k_, v["tune_mean"], v["report"], v["report_digit_words"], flush=True)
    print("best", best, table[best], "current", table["all|inf"], flush=True)
    base = {pf: round(acc(pf, "keep", 0.0, "report")[0], 2) for pf in feats}
    digits_n = {pf: acc(pf, "all", math.inf, "report", True)[1] for pf in feats}
    out = f"{a.root}/dev/gate{a.tag}_{dev['llm'].split('/')[-1]}.json"
    json.dump({"rows": a.rows, "table": table, "best": best, "reader_top_report": base, "report_digit_words_n": digits_n,
               "config": cfg, "weights": wt, "n_sentences": len(rows), "rate": rate,
               "command": "python " + " ".join(sys.argv),
               "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
               "slurm_job": os.environ.get("SLURM_JOB_ID"), "seconds": round(time.time() - t0)},
              open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
