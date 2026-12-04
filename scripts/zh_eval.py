"""Fit the noisy-channel weights on dev and score test (Phase E, Chinese braille).

Reads exp/zh/features/{dev,test}_<cond>_<llm>.jsonl (scripts/zh_features.py). A candidate's score is
    s * reader + ch * chain + br * B + llm * L
Settings (as E1/E2 of docs/design_noisy_channel.md): reader top; + tone channel; + braille prior;
+ print prior (LLM); + braille and print priors; all four. Each setting's weights are chosen on dev by
lowest CER over a grid; test CER and BLEU-4 (brltok/zh.py) are reported with the beam's oracle.
Writes exp/zh/eval_<llm>.json.

    python scripts/zh_eval.py --llm Qwen3-1.7B
"""
import argparse
import itertools
import json
import os
import subprocess
import sys

sys.path.insert(0, ".")

S = (0.25, 0.5, 1.0, 2.0)
CH = (0.1, 0.25, 0.5, 1.0)
BR = (0.1, 0.25, 0.5, 1.0)
LLM = (0.25, 0.5, 1.0, 2.0)
SETTINGS = {"reader": ("s",), "reader+channel": ("s", "ch"), "reader+braille": ("s", "br"),
            "reader+llm": ("s", "llm"), "reader+braille+llm": ("s", "br", "llm"),
            "reader+channel+braille+llm": ("s", "ch", "br", "llm"), "reader+channel+llm": ("s", "ch", "llm")}
GRID = {"s": S, "ch": CH, "br": BR, "llm": LLM}


def score(c, w):
    return w.get("s", 1.0) * c["reader"] + w.get("ch", 0) * c["chain"] + w.get("br", 0) * c["B"] + w.get("llm", 0) * c["L"]


def pick(rows, w):
    return [max(r["cands"], key=lambda c: score(c, w))["y"] if r["cands"] else "" for r in rows]


def fast_cer(rows, w):
    """CER from per-candidate edit distances cached in c["ed"] (whitespace-free strings)."""
    e = sum(max(r["cands"], key=lambda c: score(c, w))["ed"] if r["cands"] else r["glen"] for r in rows)
    return 100 * e / sum(r["glen"] for r in rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", default="Qwen3-1.7B")
    ap.add_argument("--conds", default="10per,notone")
    ap.add_argument("--dir", default="exp/zh/features")
    a = ap.parse_args()
    from brltok.zh import cer, corpus_bleu, edit_distance, norm_zh
    res = {}
    for cond in a.conds.split(","):
        dev = [json.loads(l) for l in open(f"{a.dir}/dev_{cond}_{a.llm}.jsonl", encoding="utf8")]
        test = [json.loads(l) for l in open(f"{a.dir}/test_{cond}_{a.llm}.jsonl", encoding="utf8")]
        dg, tg = [r["gold"] for r in dev], [r["gold"] for r in test]
        for r in dev:
            r["glen"] = len(norm_zh(r["gold"]))
            for c in r["cands"]:
                c["ed"] = edit_distance(norm_zh(c["y"]), norm_zh(r["gold"]))
        res[cond] = {}
        for name, keys in SETTINGS.items():
            grid = [dict(zip(keys, v)) for v in itertools.product(*(GRID[k] for k in keys))]
            if name == "reader":
                grid = [{"s": 1.0}]
            best = min(grid, key=lambda w: fast_cer(dev, w))
            hyp = pick(test, best)
            res[cond][name] = {"weights": best, "dev_cer": round(cer(pick(dev, best), dg), 2),
                               "test_cer": round(cer(hyp, tg), 2), "test_bleu": round(corpus_bleu(hyp, tg), 2)}
            print(cond, name, res[cond][name], flush=True)
        orc = [min(r["cands"], key=lambda c: edit_distance(c["y"], r["gold"]))["y"] if r["cands"] else "" for r in test]
        res[cond]["oracle"] = {"test_cer": round(cer(orc, tg), 2), "test_bleu": round(corpus_bleu(orc, tg), 2),
                               "exact_in_beam": round(100 * sum(any(c["y"] == r["gold"] for c in r["cands"]) for r in test) / len(test), 1)}
        print(cond, "oracle", res[cond]["oracle"], flush=True)
        best_name = "reader+channel+braille+llm"
        hyp = pick(test, res[cond][best_name]["weights"])
        with open(f"{a.dir}/../test_{cond}_{a.llm}_{best_name}.jsonl", "w", encoding="utf8") as f:
            for r, h in zip(test, hyp):
                f.write(json.dumps({"id": r["id"], "gold": r["gold"], "hyp": h}, ensure_ascii=False) + "\n")
    json.dump({"results": res, "llm": a.llm, "command": "python " + " ".join(sys.argv),
               "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()},
              open(f"{a.dir}/../eval_{a.llm}.json", "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
