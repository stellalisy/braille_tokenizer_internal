"""How much of the noisy-channel decoder's loss on real photos is word boundaries, and how much is
candidates? (docs/reports/photo_boundaries.md)

Photos, grade assignment, weights and channel as scripts/nc_realimg.py. For the detected braille and for
the detected braille re-segmented at the reference word boundaries (brltok.boundaries.project_boundaries
against liblouis forward translation of the label: an ORACLE, it uses the label), reports word accuracy
(realimg_score.score) of:
  top       the reader's top reading, no priors
  joint     joint decoding with the OCR channel at eps 0.1 (the reported photo setting)
  ceiling   an oracle that picks, per word, a candidate equal to a label word when one exists
plus boundary statistics, and the 235B LLM correction of liblouis on the same images, overall and split
by whether the detection has the reference word count.

    python scripts/realimg_boundary_diag.py --root exp/nc/g1 --dev exp/nc/g1/dev/e123_Qwen3-1.7B.json \
        --token exp/vocab/v2/g1_scratch_local_nonw_mix
"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")
sys.path.insert(0, "scripts/realimg")


def oracle_text(words, gold):
    """Per word, a candidate that is a label word (the one nearest in relative position), else the top."""
    out = []
    for i, w in enumerate(words):
        best, bd = None, None
        for c in w.cands:
            cw = norm(c.y)
            if len(cw) != 1:
                continue
            for j, gw in enumerate(gold):
                if gw == cw[0]:
                    d = abs(j / max(1, len(gold) - 1) - i / max(1, len(words) - 1))
                    if bd is None or d < bd:
                        best, bd = c.y, d
        out.append(best if best is not None else w.cands[0].y)
    return " ".join(out)


def main():
    global norm
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--dev", required=True)
    ap.add_argument("--token", required=True)
    ap.add_argument("--llmfix", default="exp/frontier/inputs_llmfix2/photos.json")
    ap.add_argument("--llm", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--llm-revision", default="70d244cc86ccca08cf5af4e1e306ecf908b1ad5e")
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--llm-mem", type=float, default=0.35)
    a = ap.parse_args()
    from brltok.bootstrap import paired_ratio_ci, ratio_ci
    from brltok.boundaries import intact_words, project_boundaries
    from brltok.cells import normalize
    from brltok.channel import Channel
    from brltok.nc_decode import Weights, decode, top_picks
    from brltok.nc_pipeline import LLMScorer, Pipeline, use_channel
    from nc_dev import likelihoods
    from realimg_score import score, words as norm

    dev = json.load(open(a.dev))
    cfg = dev["best"]["both"]
    key, r, p, ch = likelihoods()[cfg.split("|")[0]]
    wt = dev["table"][cfg]["weights"]
    W = Weights(r=wt["s"] * r, p=wt["s"] * p, ch=wt["s"] * ch, br=wt["br"], llm=wt["llm"])
    pipe = Pipeline(a.root, k=dev["k"], tau=dev["tau"])
    g = pipe.grade
    llm = LLMScorer(a.llm, a.llm_revision, a.llm_mem)
    prev = {(x["set"], x["id"]): x for x in json.load(open(f"{a.token}/realimg_score.json"))["rows"]}
    rows = [x for x in prev.values() if x["grade_used"] == g and x["obr"].strip()]
    fix = {(x["set"], x["id"]): x["llmfix"] for x in json.load(open(a.llmfix))["photos"][f"g{g}"]["rows"]}
    det = [normalize(x["obr"]) for x in rows]
    ref = [normalize(x["forward"]) for x in rows]
    segs = [project_boundaries(d, f) for d, f in zip(det, ref)]
    orc = [" ".join(s for s in sg if s) or d for sg, d in zip(segs, det)]   # oracle boundaries, empty words dropped
    intact = [intact_words(d, f) for d, f in zip(det, ref)]

    texts = {}
    for tag, spans in (("detected", det), ("oracle_bounds", orc)):
        built = pipe.build([[s] for s in spans], {"ocr0.1": Channel("ocr", 0.1)})
        use_channel(built, "ocr0.1")
        tp = top_picks(built)
        jp, _ = decode(built, W, pipe.braille_score, llm, rounds=a.rounds)
        texts[f"{tag}/top"] = [" ".join(w.cands[j].y for w, j in zip(it[0], pk[0])) for it, pk in zip(built, tp)]
        texts[f"{tag}/joint"] = [" ".join(w.cands[j].y for w, j in zip(it[0], pk[0])) for it, pk in zip(built, jp)]
        texts[f"{tag}/ceiling"] = [oracle_text(it[0], norm(x["gt"])) for it, x in zip(built, rows)]
    texts["liblouis"] = [x["obr_liblouis"] for x in rows]
    texts["llmfix_235b"] = [fix.get((x["set"], x["id"]), "") for x in rows]
    has_fix = np.array([(x["set"], x["id"]) in fix for x in rows])

    sc = {n: np.array([score(t, x["gt"])[:2] for t, x in zip(ts, rows)], float) for n, ts in texts.items()}
    same_count = np.array([len(d.split()) == len(f.split()) for d, f in zip(det, ref)])
    n_words = sum(len(x) for x in intact)
    res = {"grade": g, "n_images": len(rows), "label_words": int(sc["liblouis"][:, 1].sum()),
           "boundaries": {
               "images_same_word_count_pct": round(100 * same_count.mean(), 1),
               "images_all_words_intact_pct": round(100 * np.mean([all(x) for x in intact]), 1),
               "ref_words_intact_pct": round(100 * sum(sum(x) for x in intact) / max(1, n_words), 1),
               "ref_words": n_words,
               "detected_words": sum(len(d.split()) for d in det), "reference_words": sum(len(f.split()) for f in ref)},
           "word_acc_ci": {n: [round(v, 2) for v in ratio_ci(s[:, 0], s[:, 1])] for n, s in sc.items()},
           "paired": {}, "by_word_count": {}}
    for x, y in (("oracle_bounds/joint", "detected/joint"), ("oracle_bounds/joint", "llmfix_235b"),
                 ("detected/joint", "llmfix_235b"), ("oracle_bounds/ceiling", "detected/ceiling")):
        m = has_fix if "llmfix_235b" in (x, y) else np.ones(len(rows), bool)
        res["paired"][f"{x} minus {y}"] = [round(v, 3) for v in paired_ratio_ci(sc[x][m, 0], sc[x][m, 1], sc[y][m, 0], sc[y][m, 1])]
    for name, m in (("same_word_count", same_count), ("different_word_count", ~same_count)):
        res["by_word_count"][name] = {"images": int(m.sum()), "label_words": int(sc["liblouis"][m, 1].sum()),
                                      **{n: round(100 * s[m, 0].sum() / max(1, s[m, 1].sum()), 1) for n, s in sc.items()}}
    print(json.dumps(res, indent=1), flush=True)
    res["rows"] = [{"set": x["set"], "id": x["id"], "gt": x["gt"], "detected": d, "oracle_bounds": o,
                    **{n: ts[i] for n, ts in texts.items()}} for i, (x, d, o) in enumerate(zip(rows, det, orc))]
    res.update({"config": cfg, "llm": a.llm, "llm_revision": a.llm_revision, "seed": 0,
                "bootstrap": "percentile, 10k resamples over images, seed 0 (brltok/bootstrap.py)",
                "command": "python " + " ".join(sys.argv),
                "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                "slurm_job": os.environ.get("SLURM_JOB_ID")})
    os.makedirs(f"{a.root}/realimg", exist_ok=True)
    json.dump(res, open(f"{a.root}/realimg/boundary_diag.json", "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
