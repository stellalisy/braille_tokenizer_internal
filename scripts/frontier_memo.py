"""Are the real-photo labels memorized? The LLM gets the first half of each label's words as raw text
(no chat template) and continues greedily; a label counts as memorized if the first len(rest) words of
the continuation match the remaining words with word accuracy >= 80% (realimg_score.score). Labels with
fewer than 4 words are marked too short (a 1-word prefix says little). Labels: the photo rows of the G1
and G2 sets as in scripts/nc_realimg.py.

    python scripts/frontier_memo.py --model Qwen/Qwen3-235B-A22B-Instruct-2507-FP8 --revision <sha> \
        --tensor-parallel-size 4 --out exp/frontier/memo
"""
import argparse
import json
import os
import subprocess
import sys

sys.path.insert(0, ".")
sys.path.insert(0, "scripts/realimg")

THRESH = 0.8
MIN_WORDS = 4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--revision", default=None)
    ap.add_argument("--tensor-parallel-size", type=int, default=1)
    ap.add_argument("--rows", nargs=2, default=["exp/nc/g1/realimg/e5_Qwen3-1.7B.json",
                                                   "exp/nc/g2/realimg/e5_Qwen3-1.7B.json"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from realimg_score import score
    from vllm import LLM, SamplingParams
    labels = {}
    for g, path in zip((1, 2), a.rows):
        for r in json.load(open(path))["rows"]:
            labels.setdefault(" ".join(r["gt"].split()), []).append(f"g{g}|{r['set']}|{r['id']}")
    llm = LLM(model=a.model, revision=a.revision, seed=0, max_model_len=4096, gpu_memory_utilization=0.85,
              tensor_parallel_size=a.tensor_parallel_size)
    todo, out = [], []
    for gt, keys in labels.items():
        w = gt.split()
        if len(w) < MIN_WORDS:
            out.append({"gt": gt, "keys": keys, "status": "too_short"})
            continue
        h = len(w) // 2
        todo.append((gt, keys, " ".join(w[:h]), " ".join(w[h:])))
    outs = llm.generate([p for _, _, p, _ in todo],
                        [SamplingParams(temperature=0.0, max_tokens=8 * len(rest.split()) + 16) for *_, rest in todo],
                        use_tqdm=False)
    for (gt, keys, prefix, rest), o in zip(todo, outs):
        cont = " ".join(o.outputs[0].text.split()[: len(rest.split())])
        m, n = score(cont, rest)[:2]
        out.append({"gt": gt, "keys": keys, "prefix": prefix, "rest": rest, "continuation": o.outputs[0].text,
                    "acc": round(m / max(1, n), 3), "status": "memorized" if m / max(1, n) >= THRESH else "novel"})
    os.makedirs(a.out, exist_ok=True)
    summ = {s: sum(x["status"] == s for x in out) for s in ("memorized", "novel", "too_short")}
    print(summ, flush=True)
    json.dump({"summary": summ, "threshold": THRESH, "min_words": MIN_WORDS, "labels": out, "model": a.model,
               "revision": a.revision, "seed": 0, "decoding": "greedy, raw prefix, no chat template",
               "command": "python " + " ".join(sys.argv),
               "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
               "slurm_job": os.environ.get("SLURM_JOB_ID")}, open(f"{a.out}/result.json", "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
