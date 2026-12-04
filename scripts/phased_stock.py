"""Phase D baseline: the stock model asked to answer GSM8K in braille (BrailleBench EN-G and G-G).

BrailleBench prompts and scoring (`compute_braille_output_metrics`: an answer containing an English
signal scores 0; otherwise the extracted braille answer is back-translated with liblouis and
compared with the print gold). Conditions, per grade g and braille format f (ascii, unicode):
  en_g{g}_{f}   print question, answer in Grade g braille (BrailleBench EN-G{g})
  g{g}_g{g}_{f} braille question (clean Phase A input), answer in Grade g braille (G{g}-G{g})
Validity: the extracted answer is braille (no English signal) and its back-translation has no
undefined-cell escape (liblouis writes those as \\<dots>/).
Thinking off, greedy, 8,192 new tokens, chunked saving.

    python scripts/phased_stock.py --out exp/phaseD/stock
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time

ESC = re.compile(r"\\\d+/")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--revision", default="70d244cc86ccca08cf5af4e1e306ecf908b1ad5e")
    ap.add_argument("--inputs", default="data/phaseA")
    ap.add_argument("--bb", default=os.path.expandvars("$BRL_SCRATCH/ext/braillebench"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--conditions", default="en_g1_ascii,en_g1_unicode,g1_g1_ascii,g1_g1_unicode,"
                                            "en_g2_ascii,en_g2_unicode,g2_g2_ascii,g2_g2_unicode")
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--chunk", type=int, default=256)
    a = ap.parse_args()
    sys.path.insert(0, os.path.join(a.bb, "src"))
    import evaluate_braille as bb
    from vllm import LLM, SamplingParams
    os.makedirs(a.out, exist_ok=True)
    llm = LLM(model=a.model, revision=a.revision, dtype="bfloat16", seed=0, max_model_len=a.max_tokens + 2048,
              enable_prefix_caching=True, gpu_memory_utilization=0.85)
    tok = llm.get_tokenizer()
    sp = SamplingParams(temperature=0.0, max_tokens=a.max_tokens, seed=0)

    def chat(p):
        return tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)

    res_path = f"{a.out}/result.json"
    results = json.load(open(res_path)) if os.path.exists(res_path) else {}
    for cond in a.conditions.split(","):
        parts = cond.split("_")
        fmt = parts[-1]
        g = int(parts[1][1])
        if parts[0] == "en":
            cfg, src = f"EN-G{g}", "print"
        else:
            cfg, src = f"G{g}-G{g}", f"g{g}_{fmt}_p0"
        recs = [json.loads(l) for l in open(f"{a.inputs}/gsm8k/{src}.jsonl", encoding="utf8")][: a.limit]
        prompts = [bb.make_braille_prompt("gsm8k", r, bb.CONFIGS[cfg], fmt) for r in recs]
        detail = f"{a.out}/{cond}_details.jsonl"
        done = sum(1 for _ in open(detail, encoding="utf8")) if os.path.exists(detail) else 0
        t0 = time.time()
        for start in range(done, len(recs), a.chunk):
            idx = range(start, min(start + a.chunk, len(recs)))
            outs = llm.generate([chat(prompts[i]) for i in idx], sp, use_tqdm=False)
            with open(detail, "a", encoding="utf8") as f:
                for i, o in zip(idx, outs):
                    resp = o.outputs[0].text
                    gold = bb.get_gold_answers(recs[i], "gsm8k")
                    pred = bb.extract_answer(resp, braille_output=True)
                    m = bb.compute_braille_output_metrics(pred, gold, f"grade{g}", "gsm8k", fmt)
                    valid = (not m["wrote_english"]) and bool(pred.strip()) and not ESC.search(m["back_translated"])
                    f.write(json.dumps({"i": i, "gold": gold, "predicted": pred, "metrics": m, "valid": valid,
                                        "response": resp, "finish": o.outputs[0].finish_reason,
                                        "output_tokens": len(o.outputs[0].token_ids)}, ensure_ascii=False) + "\n")
        rows = [json.loads(l) for l in open(detail, encoding="utf8")]
        assert len(rows) == len(recs)
        n = len(rows)
        results[cond] = {"config": cfg, "format": fmt, "n": n,
                         "math_verify": round(100 * sum(r["metrics"]["math_verify"] for r in rows) / n, 2),
                         "em": round(100 * sum(r["metrics"]["em"] for r in rows) / n, 2),
                         "wrote_english": round(100 * sum(r["metrics"]["wrote_english"] for r in rows) / n, 2),
                         "valid_answer": round(100 * sum(r["valid"] for r in rows) / n, 2),
                         "truncated": sum(r["finish"] == "length" for r in rows),
                         "gen_seconds": round(time.time() - t0, 1)}
        print(cond, results[cond], flush=True)
        json.dump(results, open(res_path, "w"), indent=1)
    import louis
    json.dump({"command": "python " + " ".join(sys.argv), "model": a.model, "revision": a.revision,
               "thinking": False, "max_tokens": a.max_tokens, "liblouis": louis.version(),
               "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
               "braillebench_commit": subprocess.check_output(["git", "-C", a.bb, "rev-parse", "HEAD"], text=True).strip(),
               "slurm_job": os.environ.get("SLURM_JOB_ID")}, open(f"{a.out}/config.json", "w"), indent=1)


if __name__ == "__main__":
    main()
