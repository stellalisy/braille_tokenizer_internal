"""Zero-shot braille transcription by a large LLM on the real-photo set (E5 of
docs/design_noisy_channel.md): the LLM reads the recognizer's detected Unicode braille cells and
writes English print. Scored like scripts/nc_realimg.py (realimg_score.score, word accuracy against
the print label), by cell-error band, next to liblouis and the revision 2 reader from the same file.

    python scripts/frontier_transcribe.py --model Qwen/Qwen3-235B-A22B-Instruct-2507-FP8 --revision <sha> \
        --tensor-parallel-size 4 --out exp/frontier/realimg
"""
import argparse
import json
import os
import subprocess
import sys

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")
sys.path.insert(0, "scripts/realimg")

BANDS = ((0, 10), (10, 25), (25, 50), (50, 1000))
PROMPT = ("The following is English braille ({grade}, Unified English Braille) written in Unicode braille "
          "characters. It was read from a photograph by an optical braille recognizer, so some cells may be "
          "wrong, missing or extra, and line breaks may be lost. Transcribe it into English print. "
          "Output only the transcription.\n\n{braille}")


def band_of(err):
    return next(f"{lo}-{hi}" for lo, hi in BANDS if lo <= err < hi)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--revision", default=None)
    ap.add_argument("--tensor-parallel-size", type=int, default=1)
    ap.add_argument("--rows", nargs=2, default=["exp/vocab/v2/g1_scratch_local_nonw_mix/realimg_score.json",
                                                   "exp/vocab/v2/g2_scratch_local_nonw_mix/realimg_score.json"])
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from vllm import LLM, SamplingParams
    from realimg_score import score

    # each grade's file lists all 401 images; take each image from the file of the grade it is read as
    uniq = []
    for g, path in zip((1, 2), a.rows):
        uniq += [x for x in json.load(open(path))["rows"] if x["obr"].strip() and x["grade_used"] == g]
    llm = LLM(model=a.model, revision=a.revision, dtype="bfloat16", seed=0, max_model_len=8192,
              gpu_memory_utilization=0.85, tensor_parallel_size=a.tensor_parallel_size)
    tok = llm.get_tokenizer()
    sp = SamplingParams(temperature=0.0, max_tokens=a.max_tokens, seed=0)
    kw = {"enable_thinking": False} if "qwen3" in a.model.lower() else {}
    prompts = [tok.apply_chat_template([{"role": "user", "content": PROMPT.format(
        grade=f"Grade {x['grade_used']}", braille=x["obr"])}], tokenize=False, add_generation_prompt=True, **kw)
        for x in uniq]
    outs = llm.generate(prompts, sp, use_tqdm=False)
    os.makedirs(a.out, exist_ok=True)
    tot, det = {}, []
    for x, o in zip(uniq, outs):
        err = 100 * x["cell_edits"] / max(1, x["cells_ref"])
        texts = {"frontier": o.outputs[0].text.strip(), "liblouis": x["obr_liblouis"], "token_r2": x["obr_encoder"]}
        g = x["grade_used"]
        for name, t in texts.items():
            s = score(t, x["gt"])
            for k in (f"g{g}/all/{name}", f"g{g}/band{band_of(err)}/{name}"):
                v = tot.setdefault(k, [0, 0])
                v[0] += s[0]
                v[1] += s[1]
        det.append({"set": x["set"], "id": x["id"], "grade": g, "gt": x["gt"], "cell_err": round(err, 1), **texts})
    summ = {k: {"word_acc": round(100 * v[0] / max(1, v[1]), 1), "label_words": v[1]} for k, v in sorted(tot.items())}
    for k, v in summ.items():
        print(k, v, flush=True)
    with open(f"{a.out}/details.jsonl", "w", encoding="utf8") as f:
        for d in det:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    json.dump({"summary": summ, "model": a.model, "revision": a.revision, "prompt": PROMPT,
               "command": "python " + " ".join(sys.argv),
               "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
               "slurm_job": os.environ.get("SLURM_JOB_ID")}, open(f"{a.out}/result.json", "w"), indent=1)


if __name__ == "__main__":
    main()
