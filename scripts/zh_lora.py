"""Plain LoRA baseline for the Chinese track: fine-tune an LLM to transcribe tone-dropped Chinese
braille (docs/reports/chinese_lora.md).

Same training sentences and tone dropping as our reader (data/zh/train.jsonl, the corpus's 10%-tone
braille; scripts/zh_train.py --task reader). The braille goes through the stock tokenizer as Unicode
cells or as Braille ASCII (--format); one user turn (brltok.zh_lora.USER), thinking off, target the
Chinese sentence. LoRA as scripts/phasec_train.py --mode plain: all layers, r 16, alpha 32, lr 2e-4,
warmup 100 then cosine, language-modeling loss on the target. Seeded; a step's batch depends only on
(seed, step); checkpoint every --eval-every steps (resumes), with greedy dev CER on --n-dev sentences.

    python scripts/zh_lora.py train --format ascii --out exp/zh/lora/q1.7b_ascii
    python scripts/zh_lora.py fulltone
    python scripts/zh_lora.py eval --run exp/zh/lora/q1.7b_ascii --split test --conds 10per,notone,fulltone
    python scripts/zh_lora.py ci --cond 10per=<ours.jsonl> --system lora=exp/zh/lora/q1.7b_ascii --out exp/zh/lora/ci.json

eval writes <run>/{split}_{cond}.jsonl ({id, gold, hyp}) and <run>/{split}.json (CER, BLEU, seconds per
sentence). fulltone: every tone present, which neither this baseline nor our reader was trained on (see
fulltone()).
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch  # noqa: E402

sys.path.insert(0, ".")
from brltok.zh import cer, corpus_bleu  # noqa: E402
from brltok.zh_lora import clean_hyp, restore_spaces, step_indices, token_chunks, user_turn  # noqa: E402

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def load_model(model, revision, lora=None, adapter=None):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model, revision=revision)
    m = AutoModelForCausalLM.from_pretrained(model, revision=revision, torch_dtype=torch.bfloat16).cuda()
    for p in m.parameters():
        p.requires_grad_(False)
    if lora is not None:
        from peft import LoraConfig, get_peft_model
        m = get_peft_model(m, LoraConfig(r=lora["r"], lora_alpha=lora["alpha"], lora_dropout=0.0,
                                         target_modules=LORA_TARGETS, task_type="CAUSAL_LM"))
        for p in m.parameters():
            if p.requires_grad:
                p.data = p.data.float()
    if adapter is not None:
        from peft import PeftModel
        m = PeftModel.from_pretrained(m, adapter).merge_and_unload()
    return tok, m


def prompt_of(tok, braille, fmt):
    return tok.apply_chat_template([{"role": "user", "content": user_turn(braille, fmt)}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)


@torch.no_grad()
def generate(tok, model, brailles, fmt, batch=48, max_new=256):
    """Greedy transcription of each braille sentence. Longest first, left padding."""
    model.eval()
    prompts = [tok(prompt_of(tok, b, fmt), add_special_tokens=False)["input_ids"] for b in brailles]
    order = sorted(range(len(prompts)), key=lambda i: -len(prompts[i]))
    out = [""] * len(prompts)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    end = tok.convert_tokens_to_ids("<|im_end|>")
    for k in range(0, len(order), batch):
        ids = order[k: k + batch]
        L = max(len(prompts[i]) for i in ids)
        x = torch.full((len(ids), L), pad, dtype=torch.long)
        att = torch.zeros((len(ids), L), dtype=torch.long)
        for j, i in enumerate(ids):
            x[j, L - len(prompts[i]):] = torch.tensor(prompts[i])
            att[j, L - len(prompts[i]):] = 1
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = model.generate(input_ids=x.cuda(), attention_mask=att.cuda(), max_new_tokens=max_new, do_sample=False,
                               eos_token_id=[end, tok.eos_token_id], pad_token_id=pad)
        for j, i in enumerate(ids):
            out[i] = clean_hyp(tok.decode(y[j, L:], skip_special_tokens=True))
    return out


def train(a):
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed)
    tok, model = load_model(a.model, a.revision, lora={"r": a.lora_r, "alpha": a.lora_alpha})
    tr = [json.loads(l) for l in open(f"{a.data}/train.jsonl", encoding="utf8")]
    dv = [json.loads(l) for l in open(f"{a.data}/dev.jsonl", encoding="utf8")][: a.n_dev]
    if a.train_noise > 0:
        import random
        from brltok.zh_lora import add_fulltone, damaged_train_braille
        n_full = add_fulltone(tr, a.data)
        print(f"damage augmentation: {n_full} of {len(tr)} training sentences have full-tone braille", flush=True)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)

    def lr_at(s):
        if s < a.warmup:
            return (s + 1) / a.warmup
        return 0.5 * (1 + math.cos(math.pi * (s - a.warmup) / max(1, a.steps - a.warmup)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    step, history, seconds = 0, [], 0.0
    ck = f"{a.out}/ckpt.pt"
    if os.path.exists(ck):
        st = torch.load(ck, map_location="cuda", weights_only=False)
        set_peft_model_state_dict(model, st["lora"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        step, history, seconds = st["step"], st["history"], st["seconds"]
        print(f"resumed at step {step}", flush=True)
    end = tok.convert_tokens_to_ids("<|im_end|>")
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    def encode(r, nz=None):
        b = r["braille"] if nz is None else damaged_train_braille(r, a.train_noise, nz)
        p = tok(prompt_of(tok, b, a.format), add_special_tokens=False)["input_ids"]
        return p, tok(r["zh"], add_special_tokens=False)["input_ids"] + [end]

    def tensors(seqs):
        L = max(len(p) + len(t) for p, t in seqs)
        x = torch.full((len(seqs), L), pad, dtype=torch.long)
        y = torch.full((len(seqs), L), -100, dtype=torch.long)
        att = torch.zeros((len(seqs), L), dtype=torch.long)
        for j, (p, t) in enumerate(seqs):
            x[j, : len(p) + len(t)] = torch.tensor(p + t)
            y[j, len(p): len(p) + len(t)] = torch.tensor(t)
            att[j, : len(p) + len(t)] = 1
        return x.cuda(), y.cuda(), att.cuda()

    def save(final=False):
        torch.save({"lora": get_peft_model_state_dict(model), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "step": step, "history": history, "seconds": seconds}, ck + ".tmp")
        os.replace(ck + ".tmp", ck)
        json.dump({"args": vars(a), "history": history, "steps_done": step, "train_seconds": round(seconds),
                   "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1), "trainable_params": sum(p.numel() for p in params), "n_train": len(tr),
                   "command": "python " + " ".join(sys.argv),
                   "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                   "slurm_job": os.environ.get("SLURM_JOB_ID")}, open(f"{a.out}/train_log.json", "w"), indent=1)
        if final:
            model.save_pretrained(f"{a.out}/adapter")

    t0 = time.time()
    while step < a.steps:
        model.train()
        nz = random.Random(f"zh-lora-noise|{a.seed}|{step}") if a.train_noise > 0 else None
        seqs = [encode(tr[i], nz) for i in step_indices(len(tr), a.batch, a.seed, step)]
        n_tgt = sum(len(t) for _, t in seqs)
        opt.zero_grad(set_to_none=True)
        loss_v = 0.0
        # one optimizer step per batch; chunks bounded by --max-tokens only limit memory
        for chunk in token_chunks([len(p) + len(t) for p, t in seqs], a.max_tokens):
            x, y, att = tensors([seqs[i] for i in chunk])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(input_ids=x, attention_mask=att, labels=y)
            part = out.loss * (sum(len(seqs[i][1]) for i in chunk) / n_tgt)
            part.backward()
            loss_v += part.item()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        step += 1
        if step % 50 == 0:
            print(f"step {step} loss {loss_v:.4f} {time.time() - t0:.0f}s", flush=True)
        if step % a.eval_every == 0 or step == a.steps:
            seconds += time.time() - t0
            hyp = generate(tok, model, [r["braille"] for r in dv], a.format)
            c = cer(hyp, [r["zh"] for r in dv])
            history.append({"step": step, "train_loss": round(loss_v, 4), "dev_cer": round(c, 2)})
            print(f"step {step} dev CER {c:.2f} | {hyp[0][:60]} | {dv[0]['zh'][:60]}", flush=True)
            save(final=step == a.steps)
            t0 = time.time()


def evaluate(a):
    log = json.load(open(f"{a.run}/train_log.json"))
    args = log["args"]
    tok, model = load_model(args["model"], args["revision"], adapter=f"{a.run}/adapter")
    recs = [json.loads(l) for l in open(f"{a.data}/{a.split}.jsonl", encoding="utf8")]
    recs = recs[: a.limit or None]
    res = {}
    out = a.out or a.run
    os.makedirs(out, exist_ok=True)
    for cond in a.conds.split(","):
        rs = recs
        if cond not in ("10per", "notone", "fulltone"):      # damaged inputs (scripts/zh_damage_inputs.py)
            rs = [json.loads(l) for l in open(f"{a.damage_dir}/{a.split}_{cond}.jsonl", encoding="utf8")][: a.limit or None]
        if cond == "fulltone":
            rs = [json.loads(l) for l in open(f"{a.fulltone}/{a.split}.jsonl", encoding="utf8")]
            rs = [dict(r, braille_fulltone=r["braille"]) for r in rs][: a.limit or None]
        key = {"10per": "braille", "notone": "braille_notone", "fulltone": "braille_fulltone"}.get(cond, "braille")
        t0 = time.time()
        hyp = generate(tok, model, [r[key] for r in rs], args["format"])
        dt = time.time() - t0
        with open(f"{out}/{a.split}_{cond}.jsonl", "w", encoding="utf8") as f:
            for r, h in zip(rs, hyp):
                f.write(json.dumps({"id": r["id"], "gold": r["zh"], "hyp": h}, ensure_ascii=False) + "\n")
        gold = [r["zh"] for r in rs]
        res[cond] = {"cer": round(cer(hyp, gold), 2), "bleu": round(corpus_bleu(hyp, gold), 2), "n": len(rs),
                     "seconds_per_sentence": round(dt / max(1, len(rs)), 4)}
        print(cond, res[cond], flush=True)
    json.dump({"results": res, "run": a.run, "model": args["model"], "revision": args["revision"],
               "format": args["format"], "steps": log["steps_done"], "decoding": "greedy, batch 48, one H200",
               "command": "python " + " ".join(sys.argv),
               "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
               "slurm_job": os.environ.get("SLURM_JOB_ID")}, open(f"{out}/{a.split}{a.tag}.json", "w"), indent=1)


def fulltone(a):
    """Full-tone braille with word spaces for the dev/test sentences: the corpus's Full-Tone braille
    (no spaces) of the same Chinese sentence, with the word spaces of our 10%-tone braille put back
    (brltok.zh_lora.restore_spaces). Sentences that do not align are left out and counted."""
    import pandas as pd
    os.makedirs(a.out, exist_ok=True)
    man = {}
    for split, name in (("dev", "validation"), ("test", "test")):
        t = pd.read_parquet(f"{a.data}/Chinese-Braille-Dataset-Full-Tone/data/{name}-00000-of-00001.parquet")
        full = {"".join(z.split()): b.strip() for b, z in zip(t.braille_text, t.chinese_text)}
        recs = [json.loads(l) for l in open(f"{a.data}/{split}.jsonl", encoding="utf8")]
        n_found = n_tone = n_tone_10 = 0
        with open(f"{a.out}/{split}.jsonl", "w", encoding="utf8") as f:
            keep = []
            for r in recs:
                fb = full.get(r["zh"])
                n_found += fb is not None
                sp = restore_spaces("".join(fb.split()), r["braille"]) if fb is not None else None
                if sp is None:
                    continue
                keep.append(r["id"])
                n_tone += len(sp) - len(r["braille_notone"])
                n_tone_10 += len(r["braille"]) - len(r["braille_notone"])
                f.write(json.dumps({"id": r["id"], "zh": r["zh"], "braille": sp}, ensure_ascii=False) + "\n")
        man[split] = {"n": len(recs), "in_full_tone_corpus": int(n_found), "aligned": len(keep),
                      "tone_cells_full": n_tone, "tone_cells_10per": n_tone_10}
        print(split, man[split], flush=True)
    json.dump({"splits": man, "command": "python " + " ".join(sys.argv),
               "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()},
              open(f"{a.out}/manifest.json", "w"), indent=1)


def ci(a):
    """95% bootstrap CIs (brltok/bootstrap.py) for CER and BLEU of each system and the paired CER
    difference system - ours, on the sentences every system has.

    A system given as name=dir1,dir2,... is a seed average: each sentence's edit distance is the mean
    over the runs, and the denominator is the reference length (the same for every run), so its CER is
    the mean of the per-run CERs and the paired interval resamples sentences with the averaged errors.
    Per-run CERs, their mean and sample std are reported too; BLEU is not computed for an average.
    Our reader can be a seed average as well: --cond cond=file1,file2,... (one output file per seed)."""
    import numpy as np
    from brltok.bootstrap import paired_ratio_ci, ratio_ci, stat_ci
    from brltok.zh import edit_distance, norm_zh

    def fmt(t):
        return [round(float(x), 4 if k == 3 else 2) for k, x in enumerate(t)]

    def read(p):
        return {r["id"]: r for r in map(json.loads, open(p, encoding="utf8"))}

    res = {}
    for spec in a.cond:
        cond, ours = spec.split("=", 1)
        files = {"ours": ours.split(",")}
        files.update({n: [f"{d}/test_{cond}.jsonl" for d in p.split(",")] for n, p in (s.split("=", 1) for s in a.system)})
        recs = {k: [read(p) for p in ps] for k, ps in files.items()}
        ids = sorted(set.intersection(*[set(v) for vs in recs.values() for v in vs]))
        E, row = {}, {"n": len(ids), "files": files}
        N = np.array([len(norm_zh(recs["ours"][0][i]["gold"])) for i in ids], float)
        for k, runs in recs.items():
            Es = [np.array([edit_distance(norm_zh(rs[i]["hyp"]), norm_zh(rs[i]["gold"])) for i in ids], float) for rs in runs]
            E[k] = np.mean(Es, axis=0)
            row[f"cer_{k}"] = fmt(ratio_ci(E[k], N, a.reps))
            row[f"exact_{k}"] = round(float(np.mean([100 * np.mean(e == 0) for e in Es])), 1)
            if len(runs) > 1:
                per = [100 * e.sum() / N.sum() for e in Es]
                row[f"cer_{k}_per_run"] = [round(x, 2) for x in per]
                row[f"cer_{k}_mean_std"] = [round(float(np.mean(per)), 2), round(float(np.std(per, ddof=1)), 2)]
            elif not a.no_bleu:
                pairs = [(runs[0][i]["hyp"], runs[0][i]["gold"]) for i in ids]
                row[f"bleu_{k}"] = fmt(stat_ci(pairs, lambda xs: corpus_bleu([h for h, _ in xs], [r for _, r in xs]), reps=1000))
        for k in E:
            if k != "ours":
                row[f"cer_{k}_minus_ours"] = fmt(paired_ratio_ci(E[k], N, E["ours"], N, a.reps))
        res[cond] = row
        print(cond, json.dumps({k: v for k, v in row.items() if k != "files"}), flush=True)
    json.dump({"results": res, "reps": a.reps, "command": "python " + " ".join(sys.argv),
               "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()},
              open(a.out, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--out", required=True)
    t.add_argument("--format", choices=["unicode", "ascii"], required=True)
    t.add_argument("--model", default="Qwen/Qwen3-1.7B")
    t.add_argument("--revision", default="70d244cc86ccca08cf5af4e1e306ecf908b1ad5e")
    t.add_argument("--data", default="data/zh")
    t.add_argument("--steps", type=int, default=12000)
    t.add_argument("--batch", type=int, default=32)
    t.add_argument("--lr", type=float, default=2e-4)
    t.add_argument("--warmup", type=int, default=100)
    t.add_argument("--lora-r", type=int, default=16)
    t.add_argument("--lora-alpha", type=int, default=32)
    t.add_argument("--eval-every", type=int, default=1000)
    t.add_argument("--n-dev", type=int, default=200)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--max-tokens", type=int, default=16000, help="padded tokens per forward/backward chunk")
    t.add_argument("--train-noise", type=float, default=0.0,
                   help="damage augmentation: each training sentence is its full-tone or its 10%%-tone braille (1/2 "
                        "each), damaged with a mixed profile at a rate from U[0, this] "
                        "(brltok.zh_lora.damaged_train_braille), seeded per (seed, step). Dev stays clean.")
    e = sub.add_parser("eval")
    e.add_argument("--run", required=True)
    e.add_argument("--split", default="test")
    e.add_argument("--conds", default="10per,notone,fulltone")
    e.add_argument("--data", default="data/zh")
    e.add_argument("--limit", type=int, default=0)
    e.add_argument("--fulltone", default="exp/zh/lora/fulltone/data")
    e.add_argument("--damage-dir", default="data/zh/damage", help="other conditions: <damage-dir>/<split>_<cond>.jsonl")
    e.add_argument("--out", default="", help="output directory (default: the run directory)")
    e.add_argument("--tag", default="", help="suffix of the summary file <out>/<split><tag>.json")
    f = sub.add_parser("fulltone")
    f.add_argument("--data", default="data/zh")
    f.add_argument("--out", default="exp/zh/lora/fulltone/data")
    c = sub.add_parser("ci")
    c.add_argument("--cond", action="append", required=True, help="cond=path of our reader's test jsonl[,path...] (several: seed average)")
    c.add_argument("--system", action="append", required=True, help="name=run directory[,run directory...] (several: seed average)")
    c.add_argument("--no-bleu", action="store_true")
    c.add_argument("--out", required=True)
    c.add_argument("--reps", type=int, default=10000)
    a = ap.parse_args()
    {"train": train, "eval": evaluate, "fulltone": fulltone, "ci": ci}[a.cmd](a)


if __name__ == "__main__":
    main()
