"""Candidate sentences and their noisy-channel scores for Chinese braille (Phase E).

For each sentence of data/zh/<split>.jsonl and each input condition (10per: 10% of tones kept;
notone: no tones), the reader's beam gives up to --k candidate sentences y. Each candidate gets
  reader  log P_read(y | b)
  chain   tone_logp(b, liblouis(y)): log probability that the observed braille is the candidate's
          full-tone braille with tone cells dropped (brltok/zh.py)
  B       braille prior: log P_cell(liblouis(y)), the cell LM over full-tone braille
  L       print prior: log P_LLM(y) under the LLM (vLLM prompt log probability after "Text:\\n")
Writes exp/zh/features/<split>_<cond>_<llm>.jsonl (gold, candidates with features). The weights are
fitted on dev by scripts/zh_eval.py.

    python scripts/zh_features.py --split dev --conds 10per,notone
"""
import argparse
import json
import multiprocessing as mp
import os
import subprocess
import sys
import time

sys.path.insert(0, ".")


def forward(y):
    import louis
    return louis.translateString(["unicode.dis", "zhcn-g1.ctb"], y).replace("⠀", " ")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--conds", default="10per,notone")
    ap.add_argument("--data", default="data/zh")
    ap.add_argument("--reader", default="exp/zh/reader/model.pt")
    ap.add_argument("--cell-lm", default="exp/zh/cell_lm/model.pt")
    ap.add_argument("--llm", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--llm-revision", default="70d244cc86ccca08cf5af4e1e306ecf908b1ad5e")
    ap.add_argument("--llm-mem", type=float, default=0.35)
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--keep", type=float, default=0.1, help="tone keep probability of the channel")
    ap.add_argument("--out", default="exp/zh/features")
    a = ap.parse_args()
    from brltok import translate
    from brltok.nc_pipeline import LLMScorer
    pool = mp.Pool(8)                                          # fork before CUDA is initialized
    llm = LLMScorer(a.llm, a.llm_revision, a.llm_mem)          # vLLM first, then the torch models
    from brltok import cell_lm, seq2seq
    from brltok.zh import tone_logp

    t0 = time.time()
    reader, meta = seq2seq.load(a.reader)
    vocab = seq2seq.CharVocab(meta["chars"])
    lm = cell_lm.load(a.cell_lm)
    recs = [json.loads(l) for l in open(f"{a.data}/{a.split}.jsonl", encoding="utf8")]
    os.makedirs(a.out, exist_ok=True)
    for cond in a.conds.split(","):
        field = "braille" if cond == "10per" else "braille_notone"
        obs = [r[field] for r in recs]
        nb = reader.nbest([seq2seq.cell_input(b) for b in obs], k=a.k, batch=64)
        cands = []
        for lst in nb:
            seen, cs = set(), []
            for ids, lp in lst:
                if vocab.unk in ids:
                    continue
                y = vocab.decode(ids)
                if y and y not in seen:
                    seen.add(y)
                    cs.append({"y": y, "reader": lp})
            cands.append(cs)
        print(cond, "beam done", f"{time.time() - t0:.0f}s", flush=True)
        flat = [c for cs in cands for c in cs]
        fulls = pool.map(forward, [c["y"] for c in flat], chunksize=200)
        Bs = lm.score(fulls, batch=256)
        Ls = llm([c["y"] for c in flat])
        for c, f, b_, l_ in zip(flat, fulls, Bs, Ls):
            c["full"], c["B"], c["L"] = f, b_, l_
        for b, cs in zip(obs, cands):
            for c in cs:
                c["chain"] = tone_logp(b, c["full"], keep=a.keep)
        out = f"{a.out}/{a.split}_{cond}_{a.llm.split('/')[-1]}.jsonl"
        with open(out, "w", encoding="utf8") as f:
            for r, b, cs in zip(recs, obs, cands):
                f.write(json.dumps({"id": r["id"], "gold": r["zh"], "braille": b, "cands": cs}, ensure_ascii=False) + "\n")
        oracle = sum(any(c["y"] == r["zh"] for c in cs) for r, cs in zip(recs, cands)) / len(recs)
        print(cond, "written", out, "exact-in-beam", round(100 * oracle, 1), f"{time.time() - t0:.0f}s", flush=True)
    json.dump({"args": vars(a), "command": "python " + " ".join(sys.argv), "liblouis": translate.version(),
               "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
               "slurm_job": os.environ.get("SLURM_JOB_ID"), "seconds": round(time.time() - t0)},
              open(f"{a.out}/{a.split}_{a.llm.split('/')[-1]}_meta.json", "w"), indent=1)


if __name__ == "__main__":
    main()
