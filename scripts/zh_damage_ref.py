"""Reference rows of the Chinese damage experiment: systems that were NOT trained on damaged braille,
run on every damaged test condition (data/zh/damage/test_{base}_{cond}.jsonl, scripts/zh_damage_inputs.py).

  lora_clean  the clean-trained Qwen3-1.7B LoRA (exp/zh/lora/q1.7b_ascii_12k), decoding as scripts/zh_lora.py eval
  vb_mt5      the released Vision-Braille mT5 (beam 5, as scripts/zh_baselines.py --method vb_mt5)
Writes exp/zh/damage/ref_{system}/test_{base}_{cond}.jsonl ({id, gold, hyp}) and summary.json (CER, BLEU).

    python scripts/zh_damage_ref.py --systems lora_clean,vb_mt5
"""
import argparse, json, os, subprocess, sys, time
sys.path.insert(0, "."); sys.path.insert(0, "scripts")
import torch  # noqa: E402
from brltok.zh import cer, corpus_bleu  # noqa: E402
CONDS = [f"{b}_{c}" for b in ("10per", "fulltone") for c in ("clean", "w5", "w10", "o5", "o10")]
MT5 = ("Violet-yo/mt5-small-ft-Chinese-Braille", "167576c582713a95854ecb37729f2d5e0bc31fc6")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--systems", default="lora_clean,vb_mt5")
    ap.add_argument("--inputs", default="data/zh/damage")
    ap.add_argument("--out", default="exp/zh/damage")
    ap.add_argument("--lora", default="exp/zh/lora/q1.7b_ascii_12k")
    ap.add_argument("--conds", default=",".join(CONDS))
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    meta = {"command": "python " + " ".join(sys.argv), "slurm_job": os.environ.get("SLURM_JOB_ID"),
            "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()}
    for system in a.systems.split(","):
        d = f"{a.out}/ref_{system}"; os.makedirs(d, exist_ok=True)
        if system == "lora_clean":
            import zh_lora as ZL
            args = json.load(open(f"{a.lora}/train_log.json"))["args"]
            tok, model = ZL.load_model(args["model"], args["revision"], adapter=f"{a.lora}/adapter")
            run = lambda rs: ZL.generate(tok, model, [r["braille"] for r in rs], args["format"])
        else:
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
            tok = AutoTokenizer.from_pretrained(MT5[0], revision=MT5[1], use_fast=False)
            model = AutoModelForSeq2SeqLM.from_pretrained(MT5[0], revision=MT5[1]).cuda().eval()

            def run(rs):
                hyp = []
                raw = [r["raw"] for r in rs]
                for j in range(0, len(raw), 64):
                    enc = tok(raw[j:j + 64], return_tensors="pt", max_length=280, padding=True, truncation=True).to("cuda")
                    with torch.no_grad():
                        gen = model.generate(**enc, max_new_tokens=300, num_beams=5)
                    for g in tok.batch_decode(gen, skip_special_tokens=True):
                        w = g.split()
                        hyp.append("".join(w[1:] if w and w[0].isdigit() else w))
                return hyp
        res = {}
        for cond in a.conds.split(","):
            rs = [json.loads(l) for l in open(f"{a.inputs}/test_{cond}.jsonl", encoding="utf8")][: a.limit or None]
            t0 = time.time(); hyp = run(rs); dt = time.time() - t0
            with open(f"{d}/test_{cond}.jsonl", "w", encoding="utf8") as f:
                for r, h in zip(rs, hyp):
                    f.write(json.dumps({"id": r["id"], "gold": r["zh"], "hyp": h}, ensure_ascii=False) + "\n")
            gold = [r["zh"] for r in rs]
            res[cond] = {"cer": round(cer(hyp, gold), 2), "bleu": round(corpus_bleu(hyp, gold), 2), "n": len(rs), "seconds": round(dt, 1)}
            print(system, cond, res[cond], flush=True)
            json.dump({"results": res, **meta}, open(f"{d}/summary.json", "w"), indent=1)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
