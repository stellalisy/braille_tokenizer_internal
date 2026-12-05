"""LLM correction baseline: the liblouis back-translation of each question and answer choice is sent
to the LLM in a separate call asking it to correct reading errors; the corrected text then goes through
the standard print prompt (scripts/phaseA_eval.py) with the same LLM. Also corrects the real-photo
liblouis readings and scores them (scripts/realimg/realimg_score.score).

Writes <out>/{ds}/pipe_<tag>_g{g}_{cond}.jsonl (tag llmfix2 for v2, llmfix for v1) and <out>/photos.json. Greedy, thinking off. The prompt
is fixed in advance, not tuned.

    python scripts/baseline_llmfix.py --model Qwen/Qwen3-1.7B --revision <rev> --out exp/baselines/inputs_llmfix_qwen
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time

sys.path.insert(0, ".")
sys.path.insert(0, "scripts/realimg")

INSTR = ("This text was read from braille by an imperfect reader and may contain misspellings and wrong words. "
         "Rewrite it with the errors corrected. Output only the corrected text.\n\nText: ")
# v2 (default): the first version broke on Llama 3.1 8B, which answered or solved questions instead of
# correcting them and declined to correct a lone answer choice ("There is no text to correct"). v2 corrects
# the question alone, told not to answer it, and all answer choices of an item together as lettered lines.
INSTR_Q = ("The following question was read from braille by an imperfect reader and may contain misspellings "
           "and wrong words. Rewrite the question with the errors corrected. Do not answer or solve it. "
           "Output only the corrected question.\n\nQuestion: ")
INSTR_C = ("The following answer choices were read from braille by an imperfect reader and may contain "
           "misspellings and wrong words. Rewrite them with the errors corrected, one per line, keeping each "
           "letter. Do not pick an answer. Output only the corrected choices.\n\n")
CHOICE = re.compile(r"^\s*\(?([A-Ea-e])[\).:]\s*(.*\S)\s*$")


def clean_reply(t: str, src: str = "") -> str:
    t = re.sub(r"<think>.*?</think>", "", t, flags=re.S).strip()
    t = re.sub(r"^(corrected text|text)\s*:\s*", "", t, flags=re.I).strip()
    if len(t) >= 2 and t[0] == t[-1] and t[0] in "\"'":
        t = t[1:-1].strip()
    if src and "\n\n" in t and "\n\n" not in src:      # drop anything appended after the text
        t = t.split("\n\n")[0].strip()
    return t


def parse_choices(reply: str, n: int):
    """Corrected choice texts by letter order, or None if the reply does not have n lettered lines."""
    got = {}
    for line in reply.splitlines():
        m = CHOICE.match(line)
        if m:
            got.setdefault(m.group(1).upper(), m.group(2))
    letters = "ABCDE"[:n]
    if all(L in got for L in letters):
        return [got[L] for L in letters]
    # noisy input garbles the letter markers themselves; accept exactly n lines in order
    lines = [ln.strip() for ln in reply.splitlines() if ln.strip()]
    if len(lines) == n:
        return [CHOICE.match(ln).group(2) if CHOICE.match(ln) else ln for ln in lines]
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--revision", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--inputs", default="data/v2inputs")
    ap.add_argument("--conds", default="p0,p10,w10,o10")
    ap.add_argument("--version", default="v2", choices=["v1", "v2"])
    ap.add_argument("--tag", default="llmfix2")
    ap.add_argument("--tensor-parallel-size", type=int, default=1, help="GPUs for one model (large models)")
    a = ap.parse_args()
    from vllm import LLM, SamplingParams
    from realimg_score import score
    t0 = time.time()
    llm = LLM(model=a.model, revision=a.revision, dtype="bfloat16", seed=0, max_model_len=4096,
              gpu_memory_utilization=0.85, tensor_parallel_size=a.tensor_parallel_size)
    tok = llm.get_tokenizer()
    kw = {"enable_thinking": False} if "Qwen3" in a.model else {}

    def gen(instr, texts):
        uniq = list(dict.fromkeys(texts))
        prompts = [tok.apply_chat_template([{"role": "user", "content": instr + t}], tokenize=False,
                                           add_generation_prompt=True, **kw) for t in uniq]
        sps = [SamplingParams(temperature=0.0, max_tokens=min(1024, 2 * len(tok(t)["input_ids"]) + 32)) for t in uniq]
        outs = llm.generate(prompts, sps, use_tqdm=False)
        m = {t: o.outputs[0].text for t, o in zip(uniq, outs)}
        return [m[t] for t in texts]

    def fix(texts, instr=None):
        instr = instr or (INSTR if a.version == "v1" else INSTR_Q)
        return [clean_reply(r, t) or t for t, r in zip(texts, gen(instr, texts))]

    fails = {}

    stats = {}
    for ds in ("gsm8k", "commonsenseqa"):
        os.makedirs(f"{a.out}/{ds}", exist_ok=True)
        if not os.path.lexists(f"{a.out}/{ds}/print.jsonl"):
            os.symlink(os.path.abspath(f"{a.inputs}/{ds}/print.jsonl"), f"{a.out}/{ds}/print.jsonl")
        for g in (1, 2):
            for cond in a.conds.split(","):
                recs = [json.loads(l) for l in open(f"{a.inputs}/{ds}/pipe_g{g}_{cond}.jsonl", encoding="utf8")]
                if a.version == "v1":
                    texts = [r["question"] for r in recs] + [c for r in recs for c in (r.get("choices") or [])]
                    fixed = iter(fix(texts))
                    qs = [next(fixed) for _ in recs]
                    chs = [[next(fixed) for _ in (r.get("choices") or [])] for r in recs]
                else:
                    qs = fix([r["question"] for r in recs])
                    chs = [[] for _ in recs]
                    idx = [i for i, r in enumerate(recs) if r.get("choices")]
                    if idx:
                        blocks = ["\n".join(recs[i]["choices"]) for i in idx]
                        nfail = 0
                        for i, rep in zip(idx, gen(INSTR_C, blocks)):
                            n = len(recs[i]["choices"])
                            got = parse_choices(re.sub(r"<think>.*?</think>", "", rep, flags=re.S), n)
                            if got is None:
                                nfail += 1
                                chs[i] = list(recs[i]["choices"])
                            else:
                                chs[i] = [f"{L}) {t}" for L, t in zip("ABCDE", got)]
                        fails[f"{ds}/g{g}_{cond}"] = nfail
                with open(f"{a.out}/{ds}/pipe_{a.tag}_g{g}_{cond}.jsonl", "w", encoding="utf8") as f:
                    for r, q, ch in zip(recs, qs, chs):
                        r = dict(r, question=q)
                        if r.get("choices"):
                            r["choices"] = ch
                        f.write(json.dumps(r, ensure_ascii=False) + "\n")
                stats[f"{ds}/g{g}_{cond}"] = sum(q != r["question"] for q, r in zip(qs, recs))
                print(ds, g, cond, "questions changed", stats[f"{ds}/g{g}_{cond}"], len(recs), f"{time.time() - t0:.0f}s", flush=True)
    photos = {}
    for g in (1, 2):
        rows = json.load(open(f"exp/vocab/v2/g{g}_scratch_local_nonw_mix/realimg_score.json"))["rows"]
        rows = [x for x in rows if x["grade_used"] == g and x["obr"].strip()]
        fixed = fix([x["obr_liblouis"] for x in rows], INSTR if a.version == "v1" else
                    INSTR.replace("Rewrite it", "Rewrite it (it is a short passage, not a question to answer)"))
        tot = {"liblouis": [0, 0], "llmfix": [0, 0]}
        out_rows = []
        for x, t in zip(rows, fixed):
            for k, txt in (("liblouis", x["obr_liblouis"]), ("llmfix", t)):
                s = score(txt, x["gt"])
                tot[k][0] += s[0]
                tot[k][1] += s[1]
            out_rows.append({"set": x["set"], "id": x["id"], "gt": x["gt"], "liblouis": x["obr_liblouis"], "llmfix": t})
        photos[f"g{g}"] = {"images": len(rows), **{k: round(100 * v[0] / max(1, v[1]), 1) for k, v in tot.items()},
                           "label_words": tot["liblouis"][1], "rows": out_rows}
        print("photos", g, {k: v for k, v in photos[f"g{g}"].items() if k != "rows"}, flush=True)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    meta = {"model": a.model, "revision": a.revision, "version": a.version,
            "instructions": [INSTR] if a.version == "v1" else [INSTR_Q, INSTR_C], "choice_parse_failures": fails,
            "questions_changed": stats,
            "command": "python " + " ".join(sys.argv), "git_commit": commit,
            "slurm_job": os.environ.get("SLURM_JOB_ID"), "seconds": round(time.time() - t0)}
    json.dump({"photos": photos, **meta}, open(f"{a.out}/photos.json", "w"), ensure_ascii=False, indent=1)
    json.dump({"inputs_dir": a.inputs, **meta}, open(f"{a.out}/manifest.json", "w"), indent=1)


if __name__ == "__main__":
    main()
