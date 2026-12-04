"""Phase C evaluation of runs from scripts/phasec_train.py, on the Phase B harness.

Same prompts, braille inputs, decoding, extraction and scoring as scripts/phaseB_eval.py (BrailleBench
braille-input prompt in the chat template, thinking off, greedy, math_verify for GSM8K, choice scoring
for CommonsenseQA), with the braille spans embedded by:
  t4    the run's WordCellEncoder (one vector per braille word), base model unchanged
  lora  the run's stage-2 table, on the base model with the run's LoRA merged (--merged, made by
        scripts/phasec_merge.py)
Plain-baseline runs and print accuracy after LoRA go through scripts/phaseA_eval.py with the merged model.

    python scripts/phasec_eval.py --run exp/phaseC/g1_t4_s0 --conditions g1_p0,g1_p10
    python scripts/phasec_eval.py --run exp/phaseC/g1_t3_e2_lora_s0 --merged <dir> --conditions g1_p0
"""
import argparse
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, ".")
PRIMARY = {"gsm8k": "math_verify", "commonsenseqa": "choice"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--merged", default=None, help="lora runs: merged model directory")
    ap.add_argument("--out", default=None, help="default <run>/eval")
    ap.add_argument("--conditions", required=True)
    ap.add_argument("--datasets", default="gsm8k,commonsenseqa")
    ap.add_argument("--inputs", default="data/phaseA")
    ap.add_argument("--data", default="data/phaseB")
    ap.add_argument("--bb", default=os.path.expandvars("$BRL_SCRATCH/ext/braillebench"))
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--revision", default="70d244cc86ccca08cf5af4e1e306ecf908b1ad5e")
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--max-model-len", type=int, default=10240)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--chunk", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = a.out or f"{a.run}/eval"
    os.makedirs(out, exist_ok=True)
    sys.path.insert(0, os.path.join(a.bb, "src"))
    import evaluate_braille as bb
    import torch
    from transformers import AutoModelForCausalLM
    from vllm import LLM, SamplingParams
    import vllm

    from brltok.phasec_t4 import WordCellEncoder, build_t4
    from brltok.scoring import choice_correct
    from brltok.splice import Braille, build, qa_segments
    from brltok.tokenizers import RuleUnitTokenizer

    log = json.load(open(f"{a.run}/train_log.json"))
    mode, grade = log["args"]["mode"], log["args"]["grade"]
    model_id, rev = (a.merged, None) if mode == "lora" else (a.model, a.revision)
    assert mode in ("t4", "lora") and (mode != "lora" or a.merged)
    hf = AutoModelForCausalLM.from_pretrained(model_id, revision=rev, torch_dtype=torch.bfloat16)
    base = hf.get_input_embeddings().weight.detach().clone()
    del hf
    if mode == "t4":
        ck = torch.load(f"{a.run}/encoder.pt", map_location="cpu", weights_only=False)
        enc = WordCellEncoder(**ck["config"])
        enc.load_state_dict(ck["model"])
        enc = enc.to("cuda").eval()
    else:
        btok = RuleUnitTokenizer.load(f"{a.data}/tok/g{grade}_{log['args']['tok']}.json")
        table = torch.load(f"{a.run}/table.pt").to(torch.bfloat16)
        assert table.shape == (btok.vocab_size, base.shape[1])
    llm = LLM(model=model_id, revision=rev, dtype="bfloat16", seed=a.seed, max_model_len=a.max_model_len,
              enable_prompt_embeds=True, gpu_memory_utilization=0.80)
    tok = llm.get_tokenizer()
    sp = SamplingParams(temperature=0.0, max_tokens=a.max_tokens, seed=a.seed)

    def chat(p):
        return tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)

    @torch.no_grad()
    def prompt_embeds(ds, r):
        ch = [Braille(c) for c in r.get("braille_choices", [])] if ds == "commonsenseqa" else []
        segs = qa_segments(bb, ds, grade, Braille(r["braille_question"]), ch, chat=chat)
        shown = "".join(s if isinstance(s, str) else "[" + s.braille + "]" for s in segs)
        if mode == "t4":
            ex = build_t4(segs, tok)
            parts = [base[torch.tensor(v)] if k == "t" else enc(v).to("cpu", torch.bfloat16) for k, v in ex.parts]
        else:
            ex = build(segs, tok, btok)
            parts = [base[torch.tensor(v)] if k == "t" else table[torch.tensor(v)] for k, v in ex.parts]
        return torch.cat(parts), shown

    results = json.load(open(f"{out}/result.json")) if os.path.exists(f"{out}/result.json") else {}
    for ds in a.datasets.split(","):
        base_choices = {i: json.loads(l)["choices"] for i, l in
                        enumerate(open(f"{a.inputs}/{ds}/print.jsonl", encoding="utf8"))} if ds == "commonsenseqa" else {}
        for cond in a.conditions.split(","):
            key = f"{ds}/{cond}"
            if key in results and a.limit is None:
                continue
            g, p = cond.split("_")
            assert int(g[1]) == grade
            recs = [json.loads(l) for l in open(f"{a.inputs}/{ds}/{g}_unicode_{p}.jsonl", encoding="utf8")][: a.limit]
            detail = f"{out}/{ds}_{cond}_details.jsonl"
            done = sum(1 for _ in open(detail, encoding="utf8")) if os.path.exists(detail) else 0
            t0 = time.time()
            for start in range(done, len(recs), a.chunk):
                idx = range(start, min(start + a.chunk, len(recs)))
                built = [prompt_embeds(ds, recs[i]) for i in idx]
                outs = llm.generate([{"prompt_embeds": e} for e, _ in built], sp, use_tqdm=False)
                with open(detail, "a", encoding="utf8") as f:
                    for i, (e, shown), o in zip(idx, built, outs):
                        r, resp = recs[i], o.outputs[0].text
                        gold = bb.get_gold_answers(r, ds)
                        m = bb.compute_metrics(bb.extract_answer(resp), gold, ds)
                        if ds == "commonsenseqa":
                            m["choice"] = choice_correct(resp, base_choices[i], gold)
                        f.write(json.dumps({"id": r.get("id"), "prompt": shown, "gold": gold, "metrics": m,
                                            "response": resp, "finish": o.outputs[0].finish_reason,
                                            "prompt_tokens": int(e.shape[0])}, ensure_ascii=False) + "\n")
            rows = [json.loads(l) for l in open(detail, encoding="utf8")]
            assert len(rows) == len(recs)
            acc = {}
            for row in rows:
                for k, v in row["metrics"].items():
                    acc.setdefault(k, []).append(v)
            summ = {k: round(100 * sum(v) / len(v), 2) for k, v in acc.items()}
            summ.update(n=len(rows), primary=summ[PRIMARY[ds]], truncated=sum(r["finish"] == "length" for r in rows),
                        mean_prompt_tokens=round(sum(r["prompt_tokens"] for r in rows) / len(rows), 1),
                        gen_seconds=round(time.time() - t0, 1))
            results[key] = summ
            print(f"{key:28s} {summ['primary']:6.2f} trunc={summ['truncated']} ptok={summ['mean_prompt_tokens']}", flush=True)
            json.dump(results, open(f"{out}/result.json", "w"), indent=1)
    json.dump({"command": "python " + " ".join(sys.argv), "run": a.run, "mode": mode, "model": model_id,
               "revision": rev, "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
               "thinking": False, "decoding": {"temperature": 0.0, "max_tokens": a.max_tokens},
               "vllm": vllm.__version__, "slurm_job": os.environ.get("SLURM_JOB_ID")},
              open(f"{out}/config.json", "w"), indent=1)


if __name__ == "__main__":
    main()
