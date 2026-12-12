"""Photos: does a large LLM corrector do better starting from our decoder's reading than from liblouis's?

Same corrector, prompt and scoring as the photo part of scripts/baseline_llmfix.py (v2), applied to
  liblouis      the liblouis reading of the recognized cells (reproduces baseline_llmfix)
  nc_<prior>    our revision 3 joint decoding with the OCR channel (exp/nc/g*/realimg/e5_<prior>.json)
  both          one prompt holding the liblouis reading and our decoding (Qwen3-1.7B prior)
Word accuracy with 95% bootstrap intervals and paired differences against the corrected liblouis reading.

    python scripts/frontier_fix_decoder_photos.py --model Qwen/Qwen3-235B-A22B-Instruct-2507-FP8 \
        --revision <rev> --tensor-parallel-size 4 --out exp/frontier/fix_decoder
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")
sys.path.insert(0, "scripts/realimg")

PRIORS = {"q1.7b": "Qwen3-1.7B", "l8b": "Llama-3.1-8B-Instruct", "q235b": "Qwen3-235B-A22B-Instruct-2507-FP8"}
KEY = "nc_joint_ocr0.1"
INSTR_BOTH = ("The same short braille passage was read by two imperfect readers. Both readings may contain "
              "misspellings and wrong words. Write the passage with the errors corrected. Output only the "
              "corrected text.\n\nReading 1: {a}\nReading 2: {b}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--revision", default=None)
    ap.add_argument("--tensor-parallel-size", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from vllm import LLM, SamplingParams

    from baseline_llmfix import INSTR, clean_reply
    from brltok.bootstrap import paired_ratio_ci, ratio_ci
    from realimg_score import score
    t0 = time.time()
    llm = LLM(model=a.model, revision=a.revision, dtype="bfloat16", seed=0, max_model_len=4096,
              gpu_memory_utilization=0.85, tensor_parallel_size=a.tensor_parallel_size)
    tok = llm.get_tokenizer()
    kw = {"enable_thinking": False} if "Qwen3" in a.model else {}
    instr = INSTR.replace("Rewrite it", "Rewrite it (it is a short passage, not a question to answer)")

    def gen(contents, lens):
        uniq = list(dict.fromkeys(contents))
        n = dict(zip(contents, lens))
        prompts = [tok.apply_chat_template([{"role": "user", "content": c}], tokenize=False,
                                           add_generation_prompt=True, **kw) for c in uniq]
        sps = [SamplingParams(temperature=0.0, max_tokens=min(1024, 2 * n[c] + 32)) for c in uniq]
        m = {c: o.outputs[0].text for c, o in zip(uniq, llm.generate(prompts, sps, use_tqdm=False))}
        return [m[c] for c in contents]

    def ntok(t):
        return len(tok(t)["input_ids"])

    res = {}
    os.makedirs(a.out, exist_ok=True)
    for g in (1, 2):
        rows = {tag: {(r["set"], r["id"]): r for r in json.load(open(f"exp/nc/g{g}/realimg/e5_{m}.json"))["rows"]}
                for tag, m in PRIORS.items()}
        ids = [k for k in rows["q1.7b"] if all(k in v for v in rows.values())]
        gt = {k: rows["q1.7b"][k]["gt"] for k in ids}
        src = {"liblouis": {k: rows["q1.7b"][k]["liblouis"] for k in ids}}
        for tag in PRIORS:
            src[f"nc_{tag}"] = {k: rows[tag][k][KEY] for k in ids}
        texts = dict(src)
        for name, s in src.items():
            raw = gen([instr + s[k] for k in ids], [ntok(s[k]) for k in ids])
            texts[f"fix_{name}"] = {k: clean_reply(r, s[k]) or s[k] for k, r in zip(ids, raw)}
        la, nb = src["liblouis"], src["nc_q1.7b"]
        raw = gen([INSTR_BOTH.format(a=la[k], b=nb[k]) for k in ids], [max(ntok(la[k]), ntok(nb[k])) for k in ids])
        texts["fix_both"] = {k: clean_reply(r, nb[k]) or nb[k] for k, r in zip(ids, raw)}
        sc = {n: np.array([score(t[k], gt[k])[:2] for k in ids], float) for n, t in texts.items()}
        out = {"n_images": len(ids), "label_words": int(sc["liblouis"][:, 1].sum()),
               "word_acc_ci": {n: [round(v, 2) for v in ratio_ci(s[:, 0], s[:, 1])] for n, s in sc.items()}}
        b = sc["fix_liblouis"]
        out["minus_fix_liblouis"] = {n: [round(v, 3) for v in paired_ratio_ci(s[:, 0], s[:, 1], b[:, 0], b[:, 1])]
                                     for n, s in sc.items() if n.startswith("fix_") and n != "fix_liblouis"}
        out["rows"] = [{"set": k[0], "id": k[1], "gt": gt[k], **{n: t[k] for n, t in texts.items()}} for k in ids]
        res[f"g{g}"] = out
        print(g, json.dumps({k: v for k, v in out.items() if k != "rows"}), flush=True)
    res.update({"model": a.model, "revision": a.revision, "instructions": [instr, INSTR_BOTH], "decoding": KEY,
                "bootstrap": "paired percentile, 10k resamples over images, seed 0 (brltok/bootstrap.py)",
                "command": "python " + " ".join(sys.argv),
                "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                "slurm_job": os.environ.get("SLURM_JOB_ID"), "seconds": round(time.time() - t0)})
    json.dump(res, open(f"{a.out}/result.json", "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
