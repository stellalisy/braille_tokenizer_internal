"""Three reader seeds (docs/reports/decoder_ablation.md, section "Three reader seeds"): the reading-versus-
answering and noise-curve comparisons with the decoder averaged per item over reader seeds 0, 1, 2 (and the
noise-trained LoRA over its three seeds). A cell uses every reader seed whose files exist and says how many.
Paired 95% bootstrap over test items, 10,000 resamples, seed 0. Values are stored to six decimals and
rounded once, half up, when printed.

    python scripts/nc_seeds3_ci.py --out exp/nc/ablation/seeds3.json > exp/nc/ablation/seeds3_tables.md
"""
import argparse
import json
import os
import statistics as st
import subprocess
import sys

import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")
M = {"commonsenseqa": "choice", "gsm8k": "math_verify"}
DS = {"gsm8k": "GSM8K", "commonsenseqa": "CSQA"}
TYPES = {"p": "flips", "w": "writing", "o": "OCR"}
RATES = (0, 2, 5, 10)
OLD = ("p0", "p10", "w10", "o10")


def f1(x, sign=False, places="0.1"):
    from decimal import Decimal, ROUND_HALF_UP
    q = Decimal(repr(round(float(x), 6))).quantize(Decimal(places), rounding=ROUND_HALF_UP)
    return f"{q:+}" if sign else str(q)


def load(path, ds):
    rows = [json.loads(l) for l in open(path, encoding="utf8")]
    return np.array([float(r["metrics"][M[ds]]) for r in rows]), [r["gold"] for r in rows]


def stock_path(r, ds, g, c):
    if r == 0:
        return (f"exp/nc/g{g}/qa_qwen_8k/{ds}_pipe_ncjoint_g{g}_{c}_details.jsonl" if c in OLD
                else f"exp/nc/g{g}/qa_curve_8k/{ds}_pipe_nce_g{g}_{c}_details.jsonl")
    d = f"exp/nc/seeds/s{r}/g{g}"
    if c == "p0":
        return f"{d}/qa_qwen_clean_8k/{ds}_pipe_ncjoint_g{g}_p0_details.jsonl"
    if c in OLD:
        return f"{d}/{'qa_qwen_8k' if ds == 'gsm8k' else 'qa_qwen_csqa_8k'}/{ds}_pipe_ncjoint_g{g}_{c}_details.jsonl"
    one = f"{d}/qa_curve_8k/{ds}_pipe_nce_g{g}_{c}_details.jsonl"      # all six conditions in one job
    return one if os.path.exists(one) else f"{d}/qa_curve_8k_{c[0]}/{ds}_pipe_nce_g{g}_{c}_details.jsonl"   # per noise type


def lora_path(ls, r, ds, g, c):
    o = f"exp/phaseC/g{g}_plainnz_lora_s{ls}"
    if r == 0:
        return f"{o}/{'eval_dec' if c in OLD else 'eval_dec_curve'}/{ds}_pipe_{'ncjoint' if c in OLD else 'nce'}_g{g}_{c}_details.jsonl"
    if c == "p0":
        return f"{o}/eval_dec_clean_r{r}/{ds}_pipe_ncjoint_g{g}_p0_details.jsonl"
    if c in OLD:
        return f"{o}/{'eval_dec_r' if ds == 'gsm8k' else 'eval_dec_csqa_r'}{r}/{ds}_pipe_ncjoint_g{g}_{c}_details.jsonl"
    one = f"{o}/eval_dec_curve_r{r}/{ds}_pipe_nce_g{g}_{c}_details.jsonl"
    return one if os.path.exists(one) else f"{o}/eval_dec_curve_r{r}{c[0]}/{ds}_pipe_nce_g{g}_{c}_details.jsonl"


def abl_path(v, r, ds, g, c):
    if v == "e":
        return stock_path(r, ds, g, c)
    if r == 0:
        return (f"exp/nc/g{g}/qa_qwen_8k/{ds}_pipe_nctop_g{g}_{c}_details.jsonl" if v == "a"
                else f"exp/nc/g{g}/qa_abl_8k/{ds}_pipe_nc{v}_g{g}_{c}_details.jsonl")
    d = f"exp/nc/seeds/s{r}/g{g}"
    if v == "a":
        return f"{d}/{'qa_top_8k' if ds == 'gsm8k' else 'qa_top_csqa_8k'}/{ds}_pipe_nctop_g{g}_{c}_details.jsonl"
    return f"{d}/qa_abl_8k/{ds}_pipe_nc{v}_g{g}_{c}_details.jsonl"


def complete(path, n):
    if not os.path.exists(path):
        return False
    with open(path, encoding="utf8") as f:
        return sum(1 for _ in f) == n


def ci(d):
    s = f"{f1(d[0], True)} [{f1(d[1])}, {f1(d[2])}]"
    return s if (d[1] > 0 or d[2] < 0) else s + " n.s."


def verdict(d):
    return "ahead" if d[1] > 0 else "behind" if d[2] < 0 else "level"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="exp/nc/ablation/seeds3.json")
    ap.add_argument("--reps", type=int, default=10000)
    a = ap.parse_args()
    from brltok.bootstrap import paired_ratio_ci
    from nc_curve_ci import paths

    def diff(x, y):
        one = np.ones(len(x))
        return [round(float(v), 6) for v in paired_ratio_ci(x, one, y, one, a.reps)]

    pc = lambda x: round(float(100 * np.mean(x)), 6)
    cells = [(ds, g, t, r) for ds in DS for g in (1, 2) for t in TYPES for r in RATES if r or t == "p"]
    res = {"cells": {}, "ablation": {}}
    for ds, g, t, rate in cells:
        c = "p0" if rate == 0 else f"{t}{rate}"
        pp, _, bp = paths(ds, g, c)
        pipe, gold = load(pp, ds)
        n = len(gold)
        brl = [load(x, ds) for x in bp]
        assert all(x[1] == gold for x in brl)
        B = np.mean([x[0] for x in brl], axis=0)
        rs_stock = [r for r in (0, 1, 2) if complete(stock_path(r, ds, g, c), n)]
        rs_lora = [r for r in (0, 1, 2) if all(complete(lora_path(ls, r, ds, g, c), n) for ls in (0, 1, 2))]
        S_r, D_r = {}, {}
        for r in rs_stock:
            x, gx = load(stock_path(r, ds, g, c), ds)
            assert gx == gold, (ds, g, c, r)
            S_r[r] = x
        for r in rs_lora:
            xs = [load(lora_path(ls, r, ds, g, c), ds) for ls in (0, 1, 2)]
            assert all(x[1] == gold for x in xs), (ds, g, c, r)
            D_r[r] = np.mean([x[0] for x in xs], axis=0)
        row = {"n": n, "reader_seeds_stock": rs_stock, "reader_seeds_lora": rs_lora, "pipeline": pc(pipe), "lora_braille": pc(B)}
        if S_r:
            S = np.mean(list(S_r.values()), axis=0)
            row.update(reader_stock=pc(S), reader_stock_seeds={r: pc(x) for r, x in S_r.items()},
                       reader_stock_sd=round(st.stdev([pc(x) for x in S_r.values()]), 6) if len(S_r) > 1 else None,
                       reader_stock_minus_pipeline=diff(S, pipe), reader_stock_minus_lora_braille=diff(S, B))
        if D_r:
            D = np.mean(list(D_r.values()), axis=0)
            row.update(reader_lora=pc(D), reader_lora_seeds={r: pc(x) for r, x in D_r.items()},
                       reader_lora_sd=round(st.stdev([pc(x) for x in D_r.values()]), 6) if len(D_r) > 1 else None,
                       reader_lora_minus_lora_braille=diff(D, B),
                       per_seed_minus_lora_braille={r: diff(x, B) for r, x in D_r.items()})
            both = [r for r in D_r if r in S_r]
            if both:
                row["reader_lora_minus_reader_stock"] = diff(np.mean([D_r[r] for r in both], axis=0), np.mean([S_r[r] for r in both], axis=0))
                row["reader_seeds_both"] = both
        res["cells"][f"{ds}_g{g}_{t}_{rate}"] = row
        if rate == 10:      # component variants, stock model answering
            ab = {}
            for v in "abcde":
                rs = [r for r in (0, 1, 2) if complete(abl_path(v, r, ds, g, c), n)]
                xs = {r: load(abl_path(v, r, ds, g, c), ds)[0] for r in rs}
                if xs:
                    ab[v] = {"reader_seeds": rs, "acc": pc(np.mean(list(xs.values()), axis=0)), "seeds": {r: pc(x) for r, x in xs.items()},
                             "sd": round(st.stdev([pc(x) for x in xs.values()]), 6) if len(xs) > 1 else None, "_x": xs}
            for v in "abcd":
                if v in ab and "e" in ab:
                    rs = [r for r in ab[v]["reader_seeds"] if r in ab["e"]["reader_seeds"]]
                    ab[v]["minus_full"] = diff(np.mean([ab[v]["_x"][r] for r in rs], axis=0), np.mean([ab["e"]["_x"][r] for r in rs], axis=0))
                    ab[v]["minus_pipeline"] = diff(np.mean([ab[v]["_x"][r] for r in rs], axis=0), pipe)
            for v in ab:
                del ab[v]["_x"]
            res["ablation"][f"{ds}_g{g}_{t}"] = ab
    res["_meta"] = {"command": "python " + " ".join(sys.argv), "reps": a.reps, "liblouis": "3.32.0",
                    "git_commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()}
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    C = res["cells"]
    nm = lambda t, r: f"{TYPES[t]} | {r}%" if r else "clean | 0%"
    key = lambda ds, g, t, r: f"{ds}_g{g}_{t}_{r}"
    ns = lambda x: "/".join(str(v) for v in x) if x else "none"

    print("### coverage: reader seeds available per cell (LoRA answering / stock answering)\n\n| Rate | Cells | Cells with 3 reader seeds, LoRA answering | Cells with 3 reader seeds, stock answering |\n|---|---|---|---|")
    for r in RATES:
        rows = [C[key(*c)] for c in cells if c[3] == r]
        print(f"| {r}% | {len(rows)} | {sum(len(x['reader_seeds_lora']) == 3 for x in rows)} | {sum(len(x['reader_seeds_stock']) == 3 for x in rows)} |")
    print("\n### (iv) tab:rva with the reader averaged over its seeds\n\n| Task | Grade | Noise | Rate | Fine-tuned from braille | Fine-tuned from reader's print | Stock from reader's print | Reading gain | Reader seeds (fine-tuned / stock) | sd over reader seeds (fine-tuned / stock) |\n|---|---|---|---|---|---|---|---|---|---|")
    for c in cells:
        x = C[key(*c)]
        if "reader_lora" not in x:
            continue
        d = x["reader_lora_minus_lora_braille"]
        sd = lambda v: f1(v, places="0.01") if v is not None else "-"
        print(f"| {DS[c[0]]} | {c[1]} | {nm(c[2], c[3])} | {f1(x['lora_braille'])} | {f1(x['reader_lora'])} | {f1(x['reader_stock'])} | {f1(d[0], True)}{'*' if d[1] > 0 or d[2] < 0 else ''} | {ns(x['reader_seeds_lora'])} / {ns(x['reader_seeds_stock'])} | {sd(x['reader_lora_sd'])} / {sd(x['reader_stock_sd'])} |")
    print("\n### (i) reader then LoRA minus LoRA reading braille\n\n| Task | Grade | Noise | Rate | Reader seeds averaged | Seed 0 | Seed 1 | Seed 2 |\n|---|---|---|---|---|---|---|---|")
    for c in cells:
        x = C[key(*c)]
        if "reader_lora" not in x:
            continue
        ps = x["per_seed_minus_lora_braille"]
        print(f"| {DS[c[0]]} | {c[1]} | {nm(c[2], c[3])} | {ci(x['reader_lora_minus_lora_braille'])} | " + " | ".join(ci(ps[r]) if r in ps else "" for r in (0, 1, 2)) + " |")
    print("\n### (i) counts: reader then LoRA against LoRA reading braille, ahead / level / behind\n\n| Rate | Cells | Reader seeds averaged | Seed 0 | Seed 1 | Seed 2 |\n|---|---|---|---|---|---|")

    def cnt(vs):
        return f"{vs.count('ahead')} / {vs.count('level')} / {vs.count('behind')}" + ("" if vs else " (none)")
    for r in RATES:
        rows = [C[key(*c)] for c in cells if c[3] == r and "reader_lora" in C[key(*c)]]
        print(f"| {r}% | {len(rows)} | {cnt([verdict(x['reader_lora_minus_lora_braille']) for x in rows])} | "
              + " | ".join(cnt([verdict(x['per_seed_minus_lora_braille'][s]) for x in rows if s in x['per_seed_minus_lora_braille']]) for s in (0, 1, 2)) + " |")
    v = [(x["reader_lora_minus_reader_stock"], k) for k, x in C.items() if "reader_lora_minus_reader_stock" in x]
    print(f"\n### (ii) reader then LoRA minus reader then stock\n\n{len(v)} cells: {f1(min(d[0] for d, _ in v), True)} to {f1(max(d[0] for d, _ in v), True)}; smallest lower bound {f1(min(d[1] for d, _ in v), True)}; cells whose interval contains zero: {sum(not (d[1] > 0 or d[2] < 0) for d, _ in v)}.")
    sds = [(x["reader_lora_sd"], k) for k, x in C.items() if x.get("reader_lora_sd") is not None]
    sds2 = [(x["reader_stock_sd"], k) for k, x in C.items() if x.get("reader_stock_sd") is not None]
    if sds:
        print(f"\nStandard deviation across reader seeds (sample): reader then LoRA at most {f1(max(sds)[0], places='0.01')} ({max(sds)[1]}); reader then stock at most {f1(max(sds2)[0], places='0.01')} ({max(sds2)[1]}).")
    print("\n### (iii) and (iv) tab:curve, reader column on its seeds: reader then stock\n\n| Task | Grade | Noise | Rate | Pipeline | Reader (stock answers) | Fine-tuned (braille) | Reader minus pipeline | Reader minus fine-tuned | Reader seeds |\n|---|---|---|---|---|---|---|---|---|---|")
    for c in cells:
        x = C[key(*c)]
        if "reader_stock" in x:
            print(f"| {DS[c[0]]} | {c[1]} | {nm(c[2], c[3])} | {f1(x['pipeline'])} | {f1(x['reader_stock'])} | {f1(x['lora_braille'])} | {ci(x['reader_stock_minus_pipeline'])} | {ci(x['reader_stock_minus_lora_braille'])} | {ns(x['reader_seeds_stock'])} |")
    print("\n### (iii) reader then stock: ranges and counts\n\n| Rate | Cells | Reader minus pipeline, range | Smallest lower bound | Reader against fine-tuned reading braille: ahead / level / behind |\n|---|---|---|---|---|")
    for r in RATES:
        rows = [C[key(*c)] for c in cells if c[3] == r and "reader_stock" in C[key(*c)]]
        d = [x["reader_stock_minus_pipeline"] for x in rows]
        print(f"| {r}% | {len(rows)} | {f1(min(z[0] for z in d), True)} to {f1(max(z[0] for z in d), True)} | {f1(min(z[1] for z in d), True)} | {cnt([verdict(x['reader_stock_minus_lora_braille']) for x in rows])} |")
    AB = res["ablation"]
    if any(len(v.get("d", {}).get("reader_seeds", [])) > 1 for v in AB.values()):
        print("\n### component variants at 10% noise, stock model answering, reader seeds averaged\n\n| Task | Grade | Noise | Rules | (a) reader | (b) + channel | (c) + braille | (d) + LLM | (e) full | (d) minus (e) | (c) minus (e) | Reader seeds a / b / c / d / e |\n|---|---|---|---|---|---|---|---|---|---|---|---|")
        for ds in DS:
            for g in (1, 2):
                for t in TYPES:
                    ab = AB[f"{ds}_g{g}_{t}"]
                    print(f"| {DS[ds]} | {g} | {TYPES[t]} | {f1(C[key(ds, g, t, 10)]['pipeline'])} | " + " | ".join(f1(ab[v]["acc"]) if v in ab else "" for v in "abcde")
                          + f" | {ci(ab['d']['minus_full']) if 'd' in ab and 'minus_full' in ab['d'] else ''} | {ci(ab['c']['minus_full']) if 'c' in ab and 'minus_full' in ab['c'] else ''} | "
                          + " ".join(str(len(ab[v]["reader_seeds"])) if v in ab else "0" for v in "abcde") + " |")


if __name__ == "__main__":
    main()
