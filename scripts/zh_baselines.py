"""Baselines for Chinese braille with dropped tones (Phase E), on exactly the dev/test sentences of
data/zh (scripts/zh_build.py), conditions 10per (10% of tones kept) and notone.

  liblouis       liblouis 3.32.0 back-translation with zhcn-g1.ctb (one fixed character per
                 syllable; the rule-based reader)
  liblouis+llm   that output rewritten into Chinese by an LLM (Qwen3-1.7B, thinking off, greedy),
                 told it is a syllable-by-syllable transcription with wrong homophones and missing tones
  vb_mt5         Vision-Braille v1 (Violet-yo/mt5-small-ft-Chinese-Braille, trained on the 10per-Tone
                 training split), beam 5 as in its model card, on the original input string with id
  vb_qwen8b      Vision-Braille v2 (Violet-yo/Vision-Braille-Qwen3-8B), its exact prompt and the chat
                 template's default generation prompt (as its card), braille without word spaces (as in its
                 training data); greedy, or with --sample the paper's sampling settings
--full-tone feeds the liblouis baselines the full-tone braille instead (a reference: rules with every tone)
Writes exp/zh/baselines/<method>_<split>_<cond>.jsonl and prints CER and BLEU-4 (brltok/zh.py).

    python scripts/zh_baselines.py --method liblouis+llm --split test
"""
import argparse
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, ".")

REWRITE = ("下面是一段由盲文逐音节机械转写得到的中文。转写时每个音节只用一个固定的同音字，声调大多缺失，"
           "所以很多字是错的同音字。请根据上下文把它改写成正确、通顺的中文句子，只改错字，不增删内容，"
           "只输出改写后的句子。\n\n{text}")
VB_SYS = "你是一个中国盲文翻译助手，请把通用盲文转换成为汉字。"
VB_USER = "请把以下通用盲文转换成为汉字：\n盲文内容是:\n{braille}"
VB_PREFIX = "对应的中文内容是：\n"
MODELS = {"qwen": ("Qwen/Qwen3-1.7B", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"),
          "vb_mt5": ("Violet-yo/mt5-small-ft-Chinese-Braille", "167576c582713a95854ecb37729f2d5e0bc31fc6"),
          "vb_qwen8b": ("Violet-yo/Vision-Braille-Qwen3-8B", "c306aca66024162216d4bdcaf8b9e33b3e758638")}


def back(b):
    import louis
    return louis.backTranslateString(["unicode.dis", "zhcn-g1.ctb"], b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=["liblouis", "liblouis+llm", "vb_mt5", "vb_qwen8b"])
    ap.add_argument("--split", default="test")
    ap.add_argument("--conds", default="10per,notone")
    ap.add_argument("--data", default="data/zh")
    ap.add_argument("--out", default="exp/zh/baselines")
    ap.add_argument("--sample", action="store_true", help="vb_qwen8b: the paper's sampling (T 0.95, top-p 0.7, top-k 50, seed 0)")
    ap.add_argument("--full-tone", action="store_true", help="liblouis*: read the full-tone braille (reference only)")
    a = ap.parse_args()
    from brltok import translate
    from brltok.zh import cer, corpus_bleu
    recs = [json.loads(l) for l in open(f"{a.data}/{a.split}.jsonl", encoding="utf8")]
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    llm = None
    res = {}
    for cond in a.conds.split(","):
        br = [r["full"] if a.full_tone else r["braille" if cond == "10per" else "braille_notone"] for r in recs]
        extra = {}
        if a.method in ("liblouis", "liblouis+llm"):
            lib = [back(b) for b in br]
            hyp = ["".join(x.split()).replace("　", "") for x in lib]
            if a.method == "liblouis+llm":
                from vllm import LLM, SamplingParams
                if llm is None:
                    llm = LLM(model=MODELS["qwen"][0], revision=MODELS["qwen"][1], dtype="bfloat16", seed=0,
                              max_model_len=4096, gpu_memory_utilization=0.85)
                tok = llm.get_tokenizer()
                prompts = [tok.apply_chat_template([{"role": "user", "content": REWRITE.format(text=h)}], tokenize=False,
                                                   add_generation_prompt=True, enable_thinking=False) for h in hyp]
                outs = llm.generate(prompts, SamplingParams(max_tokens=512, temperature=0.0), use_tqdm=False)
                extra["liblouis"] = hyp
                hyp = [o.outputs[0].text.replace("<think>", "").replace("</think>", "").strip().split("\n")[0] for o in outs]
        elif a.method == "vb_mt5":
            import torch
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
            name, rev = MODELS["vb_mt5"]
            tok = AutoTokenizer.from_pretrained(name, revision=rev, use_fast=False)
            model = AutoModelForSeq2SeqLM.from_pretrained(name, revision=rev).cuda().eval()
            raw = [r["raw" if cond == "10per" else "raw_notone"] for r in recs]
            hyp = []
            for j in range(0, len(raw), 64):
                enc = tok(raw[j:j + 64], return_tensors="pt", max_length=280, padding=True, truncation=True).to("cuda")
                with torch.no_grad():
                    gen = model.generate(**enc, max_new_tokens=300, num_beams=5)
                for g in tok.batch_decode(gen, skip_special_tokens=True):
                    w = g.split()
                    hyp.append("".join(w[1:] if w and w[0].isdigit() else w))
        else:
            from vllm import LLM, SamplingParams
            name, rev = MODELS["vb_qwen8b"]
            if llm is None:
                llm = LLM(model=name, revision=rev, dtype="bfloat16", seed=0, max_model_len=4096,
                          gpu_memory_utilization=0.85)
            tok = llm.get_tokenizer()
            prompts = [tok.apply_chat_template([{"role": "system", "content": VB_SYS},
                                                {"role": "user", "content": VB_USER.format(braille=b.replace(" ", ""))}],
                                               tokenize=False, add_generation_prompt=True)   # template default, as its card
                       for b in br]
            sp = (SamplingParams(max_tokens=1024, temperature=0.95, top_p=0.7, top_k=50, seed=0) if a.sample
                  else SamplingParams(max_tokens=1024, temperature=0.0))
            outs = llm.generate(prompts, sp, use_tqdm=False)
            hyp = []
            for o in outs:
                t = o.outputs[0].text
                t = t.split("</think>")[-1].strip()
                hyp.append(t[len(VB_PREFIX.strip()):].strip() if t.startswith(VB_PREFIX.strip()) else t)
        gold = [r["zh"] for r in recs]
        res[cond] = {"cer": round(cer(hyp, gold), 2), "bleu": round(corpus_bleu(hyp, gold), 2), "n": len(gold)}
        print(a.method, a.split, cond, res[cond], f"{time.time() - t0:.0f}s", flush=True)
        tag = a.method + ("_sample" if a.sample else "") + ("_fulltone" if a.full_tone else "")
        with open(f"{a.out}/{tag}_{a.split}_{cond}.jsonl", "w", encoding="utf8") as f:
            for i, (r, h) in enumerate(zip(recs, hyp)):
                f.write(json.dumps({"id": r["id"], "gold": r["zh"], "hyp": h, **{k: v[i] for k, v in extra.items()}},
                                   ensure_ascii=False) + "\n")
    json.dump({"results": res, "method": a.method, "split": a.split, "models": MODELS, "rewrite_prompt": REWRITE,
               "liblouis": translate.version(), "command": "python " + " ".join(sys.argv),
               "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
               "slurm_job": os.environ.get("SLURM_JOB_ID")},
              open(f"{a.out}/{a.method + ('_sample' if a.sample else '') + ('_fulltone' if a.full_tone else '')}_{a.split}.json", "w"),
              ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
