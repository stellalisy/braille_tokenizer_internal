"""Decode the QA test inputs with ablated variants of the noisy-channel decoder
(brltok/nc_ablation.py; docs/reports/decoder_ablation.md).

  b  reader + channel, no priors          c  + braille prior, no LLM loaded at all
  d  + LLM prior, no braille prior        e  full (for timing and as a check against the existing files)
Variant a (reader top-1) and the full decoder already exist as pipe_nctop / pipe_ncjoint in
exp/nc/g{g}/inputs_qwen. Settings come from the existing dev tuning (--dev); joint decoding as in
scripts/nc_decode_inputs.py. Writes <out>/{ds}/pipe_nc{v}_g{g}_{cond}.jsonl after every cell and skips
cells that are already written, so a stopped job resumes. The LLM is loaded only if a requested
variant has an LLM weight. Times: reader beam search, candidate building (reader + translator + word
prior + channel), and each variant's decoding, per (dataset, condition).

    python scripts/nc_ablation_decode.py --root exp/nc/g1 --variants b,c --out exp/nc/g1/inputs_abl
"""
import argparse
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, ".")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--dev", default=None, help="nc_dev.py result; default <root>/dev/e123_Qwen3-1.7B.json")
    ap.add_argument("--variants", required=True, help="comma list of b,c,d,e")
    ap.add_argument("--out", required=True)
    ap.add_argument("--inputs", default="data/v2inputs")
    ap.add_argument("--datasets", default="gsm8k,commonsenseqa")
    ap.add_argument("--conds", default="p0,p10,w10,o10")
    ap.add_argument("--limit", type=int, default=None, help="first N items only (timing runs)")
    ap.add_argument("--check", default=None, help="directory with the existing pipe_nctop / pipe_ncjoint files to compare with")
    ap.add_argument("--llm", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--llm-revision", default="70d244cc86ccca08cf5af4e1e306ecf908b1ad5e")
    ap.add_argument("--llm-mem", type=float, default=0.35)
    ap.add_argument("--rounds", type=int, default=4)
    a = ap.parse_args()
    from brltok import translate
    from brltok.cells import normalize
    from brltok.channel import Channel
    from brltok.nc_ablation import readings, variant_setting
    from brltok.nc_decode import decode, top_picks
    from brltok.nc_pipeline import Pipeline, use_channel

    sys.path.insert(0, "scripts")
    from nc_dev import likelihoods

    dev_path = a.dev or f"{a.root}/dev/e123_Qwen3-1.7B.json"
    dev = json.load(open(dev_path))
    variants = a.variants.split(",")
    settings = {v: variant_setting(dev, v, likelihoods()) for v in variants}
    for v in "cde":
        if v in settings:   # with a prior, the channel-restricted choice must be nc_dev's own choice
            assert settings[v][0] == dev["best"][{"c": "braille", "d": "llm", "e": "both"}[v]], (v, settings[v][0])
    pipe = Pipeline(a.root, k=dev["k"], tau=dev["tau"])
    g = pipe.grade
    reader_t = [0.0]
    nbest0 = pipe.reader.nbest

    def timed_nbest(*args, **kw):
        t = time.time()
        out = nbest0(*args, **kw)
        reader_t[0] += time.time() - t
        return out
    pipe.reader.nbest = timed_nbest
    llm = None
    if any(settings[v][1].llm for v in variants):
        from brltok.nc_pipeline import LLMScorer
        llm = LLMScorer(a.llm, a.llm_revision, a.llm_mem)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    tag = f"{a.variants.replace(',', '')}_{a.conds.replace(',', '_')}" + (f"_limit{a.limit}" if a.limit else "")
    if a.datasets != "gsm8k,commonsenseqa":      # jobs split by dataset keep separate metadata files
        tag += "_" + a.datasets.replace(",", "_")
    meta_path = f"{a.out}/decode_meta_{tag}.json"
    os.makedirs(a.out, exist_ok=True)
    cells = json.load(open(meta_path))["cells"] if os.path.exists(meta_path) else {}
    if not os.path.exists(f"{a.out}/manifest.json"):
        json.dump({"inputs_dir": a.inputs, "git_commit": commit}, open(f"{a.out}/manifest.json", "w"))
    t0 = time.time()
    epss = sorted({s[2] for s in settings.values()})
    for ds in a.datasets.split(","):
        os.makedirs(f"{a.out}/{ds}", exist_ok=True)
        try:
            os.symlink(os.path.abspath(f"{a.inputs}/{ds}/print.jsonl"), f"{a.out}/{ds}/print.jsonl")
        except FileExistsError:
            pass
        for cond in a.conds.split(","):
            name = f"{ds}/{cond}"
            files = {v: f"{a.out}/{ds}/pipe_nc{v}_g{g}_{cond}.jsonl" for v in variants}
            if name in cells and all(os.path.exists(f) for f in files.values()):
                print("done already", name, flush=True)
                continue
            recs = [json.loads(l) for l in open(f"{a.inputs}/{ds}/g{g}_unicode_{cond}.jsonl", encoding="utf8")][: a.limit]
            items = [[normalize(r["braille_question"])] + [normalize(c) for c in r.get("braille_choices", [])] for r in recs]
            reader_t[0] = 0.0
            t = time.time()
            built = pipe.build(items, {f"mix{e}": Channel("mix", e) for e in epss})
            cell = {"n": len(recs), "words": sum(len(sp) for it in built for sp in it),
                    "rescored": sum(w.rescore for it in built for sp in it for w in sp),
                    "reader_seconds": round(reader_t[0], 2), "build_seconds": round(time.time() - t, 2), "variants": {}}
            top = top_picks(built)
            if a.check:
                old = [json.loads(l) for l in open(f"{a.check}/{ds}/pipe_nctop_g{g}_{cond}.jsonl", encoding="utf8")][: a.limit]
                cell["top_differs_from_existing"] = sum(o["question"] != readings(it, pk)[0] for o, it, pk in zip(old, built, top))
            for v in variants:
                cfg, W, eps = settings[v]
                use_channel(built, f"mix{eps}")
                if llm is not None:
                    llm.cache = {}       # so each variant pays for its own LLM calls
                t = time.time()
                picks, nr = decode(built, W, pipe.braille_score, llm, rounds=a.rounds)
                sec = time.time() - t
                outs = []
                for rec, item, pk in zip(recs, built, picks):
                    spans = readings(item, pk)
                    out = dict(rec)
                    out["question"] = spans[0]
                    if rec.get("braille_choices"):
                        out["choices"] = spans[1:]
                    outs.append(out)
                st = {"decode_seconds": round(sec, 2), "rounds": nr,
                      "changed": sum(j != 0 for pk in picks for ps in pk for j in ps)}
                if v == "e" and a.check:
                    old = [json.loads(l) for l in open(f"{a.check}/{ds}/pipe_ncjoint_g{g}_{cond}.jsonl", encoding="utf8")][: a.limit]
                    st["differs_from_existing"] = sum(o["question"] != n_["question"] or o.get("choices") != n_.get("choices")
                                                      for o, n_ in zip(old, outs))
                if not a.limit:
                    with open(files[v] + ".tmp", "w", encoding="utf8") as f:
                        for out in outs:
                            f.write(json.dumps(out, ensure_ascii=False) + "\n")
                    os.replace(files[v] + ".tmp", files[v])
                cell["variants"][v] = st
            cells[name] = cell
            print(name, json.dumps(cell), f"{time.time() - t0:.0f}s", flush=True)
            json.dump({"settings": {v: {"config": s[0], "weights": vars(s[1]), "eps": s[2]} for v, s in settings.items()},
                       "dev": dev_path, "llm": a.llm if llm is not None else None,
                       "llm_revision": a.llm_revision if llm is not None else None, "rounds": a.rounds, "k": dev["k"],
                       "tau": dev["tau"], "limit": a.limit, "cells": cells, "command": "python " + " ".join(sys.argv),
                       "git_commit": commit, "liblouis": translate.version(), "slurm_job": os.environ.get("SLURM_JOB_ID"),
                       "seconds": round(time.time() - t0)}, open(meta_path, "w"), indent=1)


if __name__ == "__main__":
    main()
