"""Chinese braille with cell damage: tune on the mixed dev set, score every test condition
(docs/reports/chinese_damage.md).

tune   reads <dir>/dev_mixed_<llm>.jsonl and <dir>/test_<cond>_<llm>.jsonl (scripts/zh_features.py with
       the damage-trained reader). Adds the damage channel brltok.zh.damage_tone_logp to every candidate
       (tone keep 0.1 for a 10%-tone input, --keep-full for a full-tone input: the reader is told the
       tone convention of its input, never the damage profile or rate). A candidate's score is
           s * reader + ch * channel + br * B + llm * L
       One weight set and one channel setting (eps, miss floor, full-tone keep) for all conditions,
       chosen on the mixed dev set by lowest CER. Settings: reader (top candidate), reader+channel,
       reader+llm, reader+channel+llm, reader+channel+braille+llm (the full reader), and
       reader+tone_channel+braille+llm (the old tone_logp in place of the damage channel).
       Writes <out>/<name>/test_<cond>.jsonl (full reader), <out>/<name>_reader_top/, <out>/<name>_tone_channel/
       and <out>/<name>/eval.json.
fixed  a reference row: candidate files scored with given weights and the stored tone_logp channel
       (the clean-trained reader with the weights it was tuned with), no tuning.
table  CER of every system and condition from the per-sentence files.

    python scripts/zh_damage_eval.py tune --dir exp/zh/damage/reader/k64/features --name ours --tests 10per_clean,...
"""
import argparse
import itertools
import json
import multiprocessing as mp
import os
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, ".")

GRID = {"s": (0.25, 0.5, 1.0, 2.0), "ch": (0.05, 0.1, 0.25, 0.5, 1.0, 2.0), "br": (0.0, 0.1, 0.25, 0.5, 1.0),
        "llm": (0.25, 0.5, 1.0, 2.0)}
EPS = (0.02, 0.05, 0.1)
MISS = (None, -6.0)
KEEP_FULL = (0.9, 0.99)
SETTINGS = {"reader": (), "reader+channel": ("s", "ch"), "reader+llm": ("s", "llm"), "reader+channel+llm": ("s", "ch", "llm"),
            "reader+channel+braille+llm": ("s", "ch", "br", "llm")}
FULL = "reader+channel+braille+llm"
TONE = "reader+tone_channel+braille+llm"


def load(p):
    return [json.loads(l) for l in open(p, encoding="utf8")]


def _chan(t):
    from brltok.zh import damage_tone_logp
    obs, full, keep, eps, miss = t
    return damage_tone_logp(obs, full, keep=keep, eps=eps, miss=miss)


def channel(rows, eps, miss, keep_full, pool):
    """[N, K] damage-channel scores of the candidates of `rows` (padding 0)."""
    tasks = [(r["braille"], c["full"], keep_full if r.get("base") in ("full", "fulltone") else 0.1, eps, miss) for r in rows for c in r["cands"]]
    vals = pool.map(_chan, tasks, chunksize=500)
    return pad(rows, iter(vals))


def pad(rows, vals):
    K = max(1, max(len(r["cands"]) for r in rows))
    M = np.zeros((len(rows), K))
    for i, r in enumerate(rows):
        for j in range(len(r["cands"])):
            M[i, j] = next(vals)
    return M


def feats(rows):
    f = {k: pad(rows, iter([c[k] for r in rows for c in r["cands"]])) for k in ("reader", "chain", "B", "L")}
    f["valid"] = pad(rows, iter([1.0 for r in rows for c in r["cands"]])) > 0
    return f


def choose(f, C, w):
    """Index of the best candidate of each row (the first one for the reader alone)."""
    s = w.get("s", 1.0) * f["reader"] + w.get("ch", 0.0) * C + w.get("br", 0.0) * f["B"] + w.get("llm", 0.0) * f["L"]
    return np.where(f["valid"], s, -np.inf).argmax(1)


def hyps(rows, idx):
    return [r["cands"][i]["y"] if r["cands"] else "" for r, i in zip(rows, idx)]


def tune(f, C, ED, glen, keys):
    """Lowest dev CER over the weight grid: (cer, weights)."""
    best = (float("inf"), {})
    for v in itertools.product(*(GRID[k] for k in keys)):
        w = dict(zip(keys, v))
        e = 100 * ED[np.arange(len(ED)), choose(f, C, w)].sum() / glen
        if e < best[0]:
            best = (e, w)
    return best


def dump(path, rows, hyp):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf8") as f:
        for r, h in zip(rows, hyp):
            f.write(json.dumps({"id": r["id"], "gold": r["gold"], "hyp": h}, ensure_ascii=False) + "\n")


def meta():
    return {"command": "python " + " ".join(sys.argv), "slurm_job": os.environ.get("SLURM_JOB_ID"),
            "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()}


def cmd_tune(a):
    from brltok.zh import cer, edit_distance, norm_zh
    pool = mp.Pool(a.procs)
    dev = load(f"{a.dir}/dev_{a.dev}_{a.llm}.jsonl")
    f = feats(dev)
    ED = pad(dev, iter([edit_distance(norm_zh(c["y"]), norm_zh(r["gold"])) for r in dev for c in r["cands"]]))
    for i, r in enumerate(dev):
        if not r["cands"]:
            ED[i, 0] = len(norm_zh(r["gold"]))
    glen = sum(len(norm_zh(r["gold"])) for r in dev)
    res = {"dev": {}, "test": {}, "channel_grid": []}
    t0 = time.time()
    best = None
    for eps, miss, kf in itertools.product(EPS, MISS, KEEP_FULL):
        C = channel(dev, eps, miss, kf, pool)
        e, w = tune(f, C, ED, glen, SETTINGS[FULL])
        res["channel_grid"].append({"eps": eps, "miss": miss, "keep_full": kf, "dev_cer": round(float(e), 3), "weights": w})
        print(res["channel_grid"][-1], flush=True)
        if best is None or e < best[0]:
            best = (e, eps, miss, kf, C)
    n_calls = len(EPS) * len(MISS) * len(KEEP_FULL) * int(f["valid"].sum())
    res["channel_timing"] = {"calls": n_calls, "seconds": round(time.time() - t0, 1), "processes": a.procs,
                             "note": "seconds include the weight grid of each channel setting"}
    _, eps, miss, kf, C = best
    res["channel"] = {"eps": eps, "miss": miss, "keep_full": kf, "keep_10per": 0.1, "profile": "mix"}
    W = {}
    for name, keys in SETTINGS.items():
        e, w = tune(f, C, ED, glen, keys)
        W[name] = w
        res["dev"][name] = {"weights": w, "dev_cer": round(e, 2)}
    e, w = tune(f, f["chain"], ED, glen, SETTINGS[FULL])
    W[TONE] = w
    res["dev"][TONE] = {"weights": w, "dev_cer": round(e, 2)}
    print(json.dumps(res["dev"]), flush=True)
    # dev CER of the full reader by base and by damage rate (description only, nothing is tuned on it)
    src = {r["id"]: r for r in load(f"{a.damage_dir}/dev_{a.dev}.jsonl")} if os.path.exists(f"{a.damage_dir}/dev_{a.dev}.jsonl") else {}
    if src:
        idx = choose(f, C, W[FULL])
        err = ED[np.arange(len(ED)), idx]
        gl = np.array([len(norm_zh(r["gold"])) for r in dev])
        for key in ("base", "profile", "rate"):
            for v in sorted({str(src[r["id"]].get(key)) for r in dev}):
                m = np.array([str(src[r["id"]].get(key)) == v for r in dev])
                res["dev"].setdefault("full_reader_breakdown", {})[f"{key}={v}"] = {"n": int(m.sum()), "cer": round(100 * err[m].sum() / gl[m].sum(), 2)}
    out_dirs = {FULL: f"{a.out}/{a.name}", "reader": f"{a.out}/{a.name}_reader_top", TONE: f"{a.out}/{a.name}_tone_channel"}
    for cond in a.tests.split(","):
        p = f"{a.dir}/test_{cond}_{a.llm}.jsonl"
        if not os.path.exists(p):
            print("MISSING", p, flush=True)
            res["test"][cond] = "missing"
            continue
        rows = load(p)
        g = feats(rows)
        t1 = time.time()
        Ct = channel(rows, eps, miss, kf, pool)
        dt = time.time() - t1
        gold = [r["gold"] for r in rows]
        res["test"][cond] = {"n": len(rows), "channel_seconds": round(dt, 1), "candidates": int(g["valid"].sum())}
        for name in list(SETTINGS) + [TONE]:
            hyp = hyps(rows, choose(g, g["chain"] if name == TONE else Ct, W[name]))
            res["test"][cond][name] = round(cer(hyp, gold), 2)
            if name in out_dirs:
                dump(f"{out_dirs[name]}/test_{cond}.jsonl", rows, hyp)
        orc = [min(r["cands"], key=lambda c: edit_distance(norm_zh(c["y"]), norm_zh(r["gold"])))["y"] if r["cands"] else "" for r in rows]
        res["test"][cond]["oracle"] = round(cer(orc, gold), 2)
        res["test"][cond]["exact_in_beam"] = round(100 * sum(any(c["y"] == r["gold"] for c in r["cands"]) for r in rows) / len(rows), 1)
        print(cond, res["test"][cond], flush=True)
    os.makedirs(f"{a.out}/{a.name}", exist_ok=True)
    json.dump({"results": res, "grid": GRID, "channel_grid_values": {"eps": EPS, "miss": MISS, "keep_full": KEEP_FULL},
               "dir": a.dir, "llm": a.llm, **meta()}, open(f"{a.out}/{a.name}/eval.json", "w"), ensure_ascii=False, indent=1)


def cmd_fixed(a):
    from brltok.zh import cer
    w = json.load(open(a.weights_from))["results"][a.weights_cond][a.weights_setting]["weights"]
    res = {}
    for cond in a.tests.split(","):
        p = f"{a.dir}/test_{cond}_{a.llm}.jsonl"
        if not os.path.exists(p):
            print("MISSING", p, flush=True)
            continue
        rows = load(p)
        g = feats(rows)
        gold = [r["gold"] for r in rows]
        hyp = hyps(rows, choose(g, g["chain"], w))
        top = hyps(rows, choose(g, g["chain"], {}))
        res[cond] = {"n": len(rows), "cer": round(cer(hyp, gold), 2), "reader_top_cer": round(cer(top, gold), 2)}
        dump(f"{a.out}/{a.name}/test_{cond}.jsonl", rows, hyp)
        print(cond, res[cond], flush=True)
    json.dump({"results": res, "weights": w, "weights_from": a.weights_from, "channel": "tone_logp as stored by scripts/zh_features.py",
               "dir": a.dir, "llm": a.llm, **meta()}, open(f"{a.out}/{a.name}/eval.json", "w"), ensure_ascii=False, indent=1)


def cmd_table(a):
    from brltok.zh import cer
    conds = a.tests.split(",")
    tab = {}
    for spec in a.system:
        name, prefix = spec.split("=", 1)
        tab[name] = {}
        for c in conds:
            p = f"{prefix}test_{c}.jsonl"
            if os.path.exists(p):
                rows = load(p)
                tab[name][c] = {"cer": round(cer([r["hyp"] for r in rows], [r["gold"] for r in rows]), 2), "n": len(rows), "file": p}
    lines = ["| System | " + " | ".join(conds) + " |", "|---|" + "---|" * len(conds)]
    for name, row in tab.items():
        lines.append(f"| {name} | " + " | ".join(f"{row[c]['cer']:.2f}" if c in row else "" for c in conds) + " |")
    print("\n".join(lines), flush=True)
    json.dump({"table": tab, "markdown": "\n".join(lines), **meta()}, open(a.out, "w"), ensure_ascii=False, indent=1)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("tune", "fixed"):
        p = sub.add_parser(c)
        p.add_argument("--dir", required=True)
        p.add_argument("--name", required=True)
        p.add_argument("--tests", required=True)
        p.add_argument("--out", default="exp/zh/damage")
        p.add_argument("--llm", default="Qwen3-1.7B")
        if c == "tune":
            p.add_argument("--dev", default="mixed")
            p.add_argument("--damage-dir", default="data/zh/damage")
            p.add_argument("--procs", type=int, default=8)
        else:
            p.add_argument("--weights-from", required=True)
            p.add_argument("--weights-cond", default="10per")
            p.add_argument("--weights-setting", default="reader+channel+braille+llm")
    t = sub.add_parser("table")
    t.add_argument("--system", action="append", required=True, help="name=path prefix of test_<cond>.jsonl")
    t.add_argument("--tests", required=True)
    t.add_argument("--out", default="exp/zh/damage/table.json")
    a = ap.parse_args()
    {"tune": cmd_tune, "fixed": cmd_fixed, "table": cmd_table}[a.cmd](a)


if __name__ == "__main__":
    main()
