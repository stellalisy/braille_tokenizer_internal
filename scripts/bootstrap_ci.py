"""95% bootstrap intervals for the headline comparisons (RESULTS.md, revision 3 and Phase E).

QA (items resampled; paired across systems on the same items): revision 3 joint decoding against the
liblouis pipeline and, for Qwen3-1.7B, revision 2 n-best rescoring; thinking-on runs against the
pipeline. Real photos: word accuracy, images resampled. Chinese: CER (sentences resampled, paired) and
BLEU (2,000 resamples). 10,000 resamples unless noted, seed 0.

    python scripts/bootstrap_ci.py --out exp/ci
"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, "scripts/realimg")

DS = {"gsm8k": "math_verify", "commonsenseqa": "choice"}
CONDS = ("p0", "p10", "w10", "o10")


def correct(path, ds):
    out = []
    for line in open(path, encoding="utf8"):
        out.append(float(json.loads(line)["metrics"][DS[ds]]))
    return np.array(out)


def qa_paths(model, g, c, ds):
    p = {}
    m = "qwen" if model == "Qwen3-1.7B" else "llama"
    p["rev3_joint"] = f"exp/nc/g{g}/qa_{m}/{ds}_pipe_ncjoint_g{g}_{c}_details.jsonl"
    if m == "qwen":
        p["pipeline"] = f"exp/v2llm/print_pipe/{ds}_pipe_g{g}_{c}_details.jsonl"
        p["rev2_rescored"] = f"exp/vocab/v2/g{g}_scratch_local_nonw_mix/llm_rescore/{ds}_g{g}_{c}_details.jsonl"
    else:
        d = "exp/v2llm/llama_print_pipe" if g == 1 else "exp/v2llm/llama_pipe_g2"
        p["pipeline"] = f"{d}/{ds}_pipe_g{g}_{c}_details.jsonl"
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="exp/ci")
    ap.add_argument("--reps", type=int, default=10000)
    a = ap.parse_args()
    from brltok.bootstrap import paired_ratio_ci, ratio_ci, stat_ci
    os.makedirs(a.out, exist_ok=True)
    res = {"qa": {}, "thinking": {}, "photos": {}, "chinese": {}}

    def fmt(t):
        return [round(float(x), 2) if isinstance(x, (float, np.floating)) else x for x in t]

    for model in ("Qwen3-1.7B", "Llama-3.1-8B-Instruct"):
        for g in (1, 2):
            for c in CONDS:
                for ds in DS:
                    paths = qa_paths(model, g, c, ds)
                    if not all(os.path.exists(x) for x in paths.values()):
                        print("missing", model, g, c, ds, [x for x in paths.values() if not os.path.exists(x)])
                        continue
                    v = {k: correct(x, ds) for k, x in paths.items()}
                    n = len(v["rev3_joint"])
                    assert all(len(x) == n for x in v.values()), (model, g, c, ds)
                    one = np.ones(n)
                    row = {k: fmt(ratio_ci(x, one, a.reps)) for k, x in v.items()}
                    for other in [k for k in v if k != "rev3_joint"]:
                        row[f"rev3_minus_{other}"] = fmt(paired_ratio_ci(v["rev3_joint"], one, v[other], one, a.reps))
                    res["qa"][f"{model}|g{g}|{c}|{ds}"] = row
                    print(model, g, c, ds, {k: row[k] for k in row if "minus" in k}, flush=True)
    # thinking on, Qwen3-1.7B: rev3 joint against the pipeline
    for g in (1, 2):
        for c in CONDS:
            for ds in DS:
                r3 = f"exp/nc/g{g}/qa_qwen_thinking/{c}/{ds}_pipe_ncjoint_g{g}_{c}_details.jsonl"
                pp = (f"exp/v2llm/thinking/pipe_g{g}_{c}/{ds}_pipe_g{g}_{c}_details.jsonl" if c in ("w10", "o10")
                      else f"exp/phaseA/qwen3-1.7b-thinking-32k/print_pipe/{ds}_pipe_g{g}_{c}_details.jsonl")
                if not (os.path.exists(r3) and os.path.exists(pp)):
                    continue
                key = "choice" if ds == "commonsenseqa" else "math_verify"
                A = correct(r3, ds)
                if ds == "commonsenseqa" and "choice" not in json.loads(open(pp).readline())["metrics"]:
                    continue
                B = correct(pp, ds)
                if len(A) != len(B):
                    continue
                one = np.ones(len(A))
                res["thinking"][f"g{g}|{c}|{ds}"] = {"rev3_joint": fmt(ratio_ci(A, one, a.reps)),
                                                    "pipeline": fmt(ratio_ci(B, one, a.reps)),
                                                    "rev3_minus_pipeline": fmt(paired_ratio_ci(A, one, B, one, a.reps))}
    # real photos (word accuracy, images resampled)
    from realimg_score import score
    for g in (1, 2):
        for m in ("Qwen3-1.7B", "Llama-3.1-8B-Instruct"):
            f = f"exp/nc/g{g}/realimg/e5_{m}.json"
            if not os.path.exists(f):
                continue
            rows = json.load(open(f))["rows"]
            names = [k for k in ("liblouis", "token_r2", "nc_top", "nc_joint", "nc_joint_ocr0.1") if k in rows[0]]
            sc = {k: np.array([score(r[k], r["gt"])[:2] for r in rows], float) for k in names}
            row = {k: fmt(ratio_ci(sc[k][:, 0], sc[k][:, 1], a.reps)) for k in names}
            for best in ("nc_joint", "nc_joint_ocr0.1"):
                for other in ("liblouis", "token_r2"):
                    row[f"{best}_minus_{other}"] = fmt(paired_ratio_ci(sc[best][:, 0], sc[best][:, 1], sc[other][:, 0],
                                                                      sc[other][:, 1], a.reps))
            res["photos"][f"g{g}|{m}"] = row
            print("photos", g, m, {k: row[k] for k in row if "minus" in k}, flush=True)
    # Chinese (CER paired, BLEU)
    from brltok.zh import corpus_bleu, edit_distance, norm_zh
    for tag, base in (("10per", "_10per"), ("notone", "_notone")):
        sys_files = {"ours_full": f"exp/zh/test_{tag}_Qwen3-1.7B_reader+channel+braille+llm.jsonl",
                     "vb_mt5": f"exp/zh/baselines/vb_mt5_test{base}.jsonl",
                     "vb_qwen8b": f"exp/zh/baselines/vb_qwen8b_test{base}.jsonl",
                     "liblouis": f"exp/zh/baselines/liblouis_test{base}.jsonl"}
        if not all(os.path.exists(x) for x in sys_files.values()):
            continue
        recs = {k: {r["id"]: r for r in map(json.loads, open(x, encoding="utf8"))} for k, x in sys_files.items()}
        ids = sorted(set.intersection(*[set(v) for v in recs.values()]))
        E, N, H = {}, None, {}
        for k, rs in recs.items():
            e, n = [], []
            for i in ids:
                h, r = norm_zh(rs[i]["hyp"]), norm_zh(rs[i]["gold"])
                e.append(edit_distance(h, r))
                n.append(len(r))
            E[k], N = np.array(e, float), np.array(n, float)
            H[k] = [(rs[i]["hyp"], rs[i]["gold"]) for i in ids]
        row = {"n": len(ids)}
        for k in E:
            row[f"cer_{k}"] = fmt(ratio_ci(E[k], N, a.reps))
            row[f"bleu_{k}"] = fmt(stat_ci(H[k], lambda xs: corpus_bleu([h for h, _ in xs], [r for _, r in xs]),
                                           reps=1000))
        for other in ("vb_mt5", "vb_qwen8b", "liblouis"):
            row[f"cer_ours_minus_{other}"] = fmt(paired_ratio_ci(E["ours_full"], N, E[other], N, a.reps))
        res["chinese"][tag] = row
        print("chinese", tag, {k: v for k, v in row.items() if k.startswith("cer")}, flush=True)
    res["meta"] = {"reps": a.reps, "seed": 0, "alpha": 0.05, "command": "python " + " ".join(sys.argv),
                   "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()}
    json.dump(res, open(f"{a.out}/ci.json", "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
