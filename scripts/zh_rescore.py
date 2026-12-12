"""Swap the print prior in Chinese candidate files without redoing the beam (docs/reports/chinese_lora.md).

Reads <dir>/<split>_<cond>_<from>.jsonl (scripts/zh_features.py), rescores every candidate sentence with
another LLM and writes <dir>/<split>_<cond>_<llm>.jsonl with only the "L" feature replaced. The beam is
the slow part of zh_features.py and does not depend on the LLM.

    python scripts/zh_rescore.py --dir exp/zh/beam/k64/features --split test --llm Qwen/Qwen3-8B \
        --llm-revision b968826d9c46dd6066d109eabc6255188de91218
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
    ap.add_argument("--dir", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--conds", default="10per,notone")
    ap.add_argument("--from-llm", default="Qwen3-1.7B")
    ap.add_argument("--llm", required=True)
    ap.add_argument("--llm-revision", required=True)
    ap.add_argument("--llm-mem", type=float, default=0.35)
    a = ap.parse_args()
    from brltok.nc_pipeline import LLMScorer
    llm = LLMScorer(a.llm, a.llm_revision, a.llm_mem)
    name = a.llm.split("/")[-1]
    t0 = time.time()
    secs = {}
    for cond in a.conds.split(","):
        rows = [json.loads(l) for l in open(f"{a.dir}/{a.split}_{cond}_{a.from_llm}.jsonl", encoding="utf8")]
        flat = [c for r in rows for c in r["cands"]]
        t1 = time.time()
        for c, l_ in zip(flat, llm([c["y"] for c in flat])):
            c["L"] = l_
        secs[cond] = round(time.time() - t1)
        with open(f"{a.dir}/{a.split}_{cond}_{name}.jsonl", "w", encoding="utf8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(cond, "rescored", len(flat), "candidates", f"{secs[cond]}s", flush=True)
    json.dump({"args": vars(a), "command": "python " + " ".join(sys.argv), "llm_seconds": secs,
               "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
               "slurm_job": os.environ.get("SLURM_JOB_ID"), "seconds": round(time.time() - t0)},
              open(f"{a.dir}/{a.split}_{name}_meta.json", "w"), indent=1)
    sys.stdout.flush()
    os._exit(0)   # vLLM can abort at interpreter teardown after everything is written


if __name__ == "__main__":
    main()
