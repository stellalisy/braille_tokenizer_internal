"""Phase C training: T4 cell encoder, stage-2 LoRA, and the plain LoRA baseline (Qwen3-1.7B).

Same data, batch mix (half BrailleBench braille-input QA with the frozen model's own print answers,
half transcription "Braille:" + braille + "\\nPrint:" -> print), schedule and loss as stage 1
(scripts/phaseB_train.py): language-modeling loss on the target + lam * word-level distillation.

  --mode t4     brltok.phasec_t4.WordCellEncoder gives one vector per braille word; base frozen.
                The encoder is first fitted to the mean base embedding of each print word (E2 analogue).
  --mode lora   stage 2: the stage-1 table (--init-table, keeps training) plus LoRA on the lowest
                layers (--lora-layers). The distillation teacher is the base model with the adapter off.
  --mode plain  the outline's plain baseline: no braille input layer; braille is Braille ASCII text
                through the stock tokenizer (the format of the Phase A ascii conditions), LoRA on
                --lora-layers (default all), language-modeling loss only.

Base weights outside LoRA are hashed (brltok.phasec_t4.base_hash) at start and end and must match.
Checkpoints every --save-every steps; a run resumes from <out>/ckpt.pt. Outputs: <out>/encoder.pt (t4),
<out>/table.pt (lora), <out>/adapter/ (lora, plain), <out>/train_log.json.

    python scripts/phasec_train.py --mode t4 --grade 1 --out exp/phaseC/g1_t4_s0
    python scripts/phasec_train.py --mode lora --grade 1 --init-table exp/phaseB/train/g1_t3_e2_s0/table.pt --out exp/phaseC/g1_t3_e2_lora_s0
    python scripts/phasec_train.py --mode plain --grade 1 --out exp/phaseC/g1_plain_lora_s0
"""
import argparse
import json
import math
import os
import random
import subprocess
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")

from brltok.bridge import freeze  # noqa: E402
from brltok.cells import normalize, to_ascii  # noqa: E402
from brltok.noise import mixed_noiser  # noqa: E402
from brltok.phasec_t4 import WordCellEncoder, base_hash, build_t4, span_words, word_targets  # noqa: E402
from brltok.splice import Braille, build, qa_segments  # noqa: E402
from phaseB_train import PREFIX, SUFFIX, Table, load_tok, qa_example  # noqa: E402

_BRF_LOWER = str.maketrans("@[\\]^", "`{|}~")   # as scripts/phaseA_build_inputs.py (the test ASCII format)


def ascii6(braille: str, brf_lower: bool = False, noiser=None) -> str:
    """Braille ASCII of a span; dots 7 and 8 (rare in the training braille, absent from the test inputs)
    are dropped because Braille ASCII has no characters for them. noiser: f(braille) -> noisy braille,
    applied to the normalized Unicode braille first. brf_lower: the five characters the test inputs
    write in their lower-case BRF form."""
    b = normalize(braille)
    if noiser is not None:
        b = noiser(b)
    s = to_ascii("".join(chr(0x2800 + ((ord(c) - 0x2800) & 63)) if 0x2800 <= ord(c) <= 0x28FF else c for c in b))
    return s.translate(_BRF_LOWER) if brf_lower else s


LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def parse_layers(s, n):
    if s == "all":
        return list(range(n))
    out = []
    for part in s.split(","):
        if "-" in part:
            lo, hi = part.split("-")
            out += list(range(int(lo), int(hi) + 1))
        elif part:
            out.append(int(part))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["t4", "lora", "plain"], required=True)
    ap.add_argument("--grade", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--init-table", default=None, help="lora: stage-1 table.pt (T3)")
    ap.add_argument("--tok", default="t3", help="lora: tokenizer of the stage-1 table")
    ap.add_argument("--lora-layers", default=None, help="e.g. 0-3 or all (default: lora 0-3, plain all)")
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-lr", type=float, default=2e-4)
    ap.add_argument("--data", default="data/phaseB")
    ap.add_argument("--qa", default="data/phaseB/qa")
    ap.add_argument("--bb", default=os.path.expandvars("$BRL_SCRATCH/ext/braillebench"))
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--revision", default="70d244cc86ccca08cf5af4e1e306ecf908b1ad5e")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--qa-share", type=float, default=0.5)
    ap.add_argument("--lr", type=float, default=1e-3, help="braille input layer")
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--layers", default="4,8,14")
    ap.add_argument("--max-target", type=int, default=1024)
    ap.add_argument("--t4-d", type=int, default=512)
    ap.add_argument("--t4-layers", type=int, default=3)
    ap.add_argument("--t4-fit-steps", type=int, default=3000)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--save-every", type=int, default=250)
    ap.add_argument("--n-dev", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train-noise", type=float, default=0.0,
                    help="plain: max noise rate for training braille; each example draws a profile from "
                         "flip / writing / ocr and a rate from U[0, max] (brltok.noise.mixed_noiser). Dev stays clean.")
    ap.add_argument("--brf-lower", action="store_true",
                    help="plain: write @[\\]^ as `{|}~, the form of the Phase A ascii test inputs")
    a = ap.parse_args()
    assert a.train_noise == 0 or a.mode == "plain", "--train-noise is implemented for --mode plain"
    a.device = "cuda" if torch.cuda.is_available() else "cpu"
    if a.mode == "plain":
        a.lam = 0.0
    layers = [int(x) for x in a.layers.split(",") if x]
    os.makedirs(a.out, exist_ok=True)
    random.seed(a.seed)
    torch.manual_seed(a.seed)

    sys.path.insert(0, os.path.join(a.bb, "src"))
    import evaluate_braille as bb
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model, revision=a.revision)
    model = AutoModelForCausalLM.from_pretrained(a.model, revision=a.revision, torch_dtype=torch.bfloat16).to(a.device)
    freeze(model)
    h0 = base_hash(model)
    base = model.get_input_embeddings()
    base_emb = base.weight.detach().float().cpu()
    g = a.grade
    log = {"args": dict(vars(a)), "base_hash": h0}

    use_lora = a.mode in ("lora", "plain")
    if use_lora:
        from peft import LoraConfig, get_peft_model
        n_layers = model.config.num_hidden_layers
        ll = parse_layers(a.lora_layers or ("0-3" if a.mode == "lora" else "all"), n_layers)
        cfg = LoraConfig(r=a.lora_r, lora_alpha=a.lora_alpha, lora_dropout=0.0, target_modules=LORA_TARGETS,
                         layers_to_transform=ll, bias="none")
        model = get_peft_model(model, cfg)
        for n, p in model.named_parameters():
            if p.requires_grad:
                p.data = p.data.float()
        log["lora_layers"] = ll

    tr = [json.loads(l) for l in open(f"{a.data}/train.jsonl", encoding="utf8")]
    tr = [{"text": r["text"], f"g{g}": r[f"g{g}"]} for r in tr]
    dev = [json.loads(l) for l in open(f"{a.data}/dev.jsonl", encoding="utf8")][: a.n_dev]
    qa_tr = [json.loads(l) for l in open(f"{a.qa}/train.jsonl", encoding="utf8")]
    qa_dev = [json.loads(l) for l in open(f"{a.qa}/dev.jsonl", encoding="utf8")]
    qa_dev = [r for r in qa_dev if r["ds"] == "gsm8k"][:100] + [r for r in qa_dev if r["ds"] == "commonsenseqa"][:100]

    emb, btok = None, None
    if a.mode == "t4":
        emb = WordCellEncoder(base_emb.shape[1], d=a.t4_d, layers=a.t4_layers).to(a.device)
        pairs = {}
        for r in tr[:200000]:
            bw, pw = span_words(r[f"g{g}"]), r["text"].split()
            if len(bw) == len(pw):
                for b_, p_ in zip(bw, pw):
                    pairs.setdefault(b_, p_)
        words = list(pairs)
        if not os.path.exists(f"{a.out}/ckpt.pt"):
            tgt = word_targets([pairs[w] for w in words], tok, base_emb)
            log["t4_fit"] = emb.fit(words, tgt, steps=a.t4_fit_steps, seed=a.seed)
            print("t4 fit", log["t4_fit"], flush=True)
    elif a.mode == "lora":
        btok = load_tok(a.data, g, a.tok)
        emb = Table(torch.load(a.init_table)).to(a.device)
        assert emb.weight.shape == (btok.vocab_size, base_emb.shape[1])

    def chat(p):
        return tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)

    eos = tok.decode([tok.convert_tokens_to_ids("<|im_end|>")])

    class Plain:
        def __init__(self, prompt, target):
            self.parts = [("t", tok(prompt, add_special_tokens=False)["input_ids"])]
            self.target = tok(target, add_special_tokens=False)["input_ids"]
            self.teacher, self.pairs = [], []

        @property
        def n_prompt(self):
            return len(self.parts[0][1])

    def mk(segs, target):
        if a.mode == "t4":
            return build_t4(segs, tok, target)
        return build(segs, tok, btok, target)

    def ex_tr(r, nz=None):
        if a.mode == "plain":
            f = mixed_noiser(a.train_noise, nz) if nz is not None else None
            return Plain(PREFIX + ascii6(r[f"g{g}"], a.brf_lower, f) + SUFFIX, " " + r["text"])
        return mk([PREFIX, Braille(r[f"g{g}"], r["text"]), SUFFIX], " " + r["text"])

    def ex_qa(r, nz=None):
        if a.mode == "plain":
            f = mixed_noiser(a.train_noise, nz) if nz is not None else None
            rec = {"braille_question": ascii6(r[f"g{g}_question"], a.brf_lower, f),
                   "braille_choices": [ascii6(c, a.brf_lower, f) for c in r.get(f"g{g}_choices", [])]}
            ex = Plain(chat(bb.make_braille_prompt(r["ds"], rec, bb.CONFIGS[f"G{g}-EN"], "ascii")), r["response"] + eos)
        else:
            segs, tgt = qa_example(bb, chat, r, g, eos)
            ex = mk(segs, tgt)
        ex.target = ex.target[: a.max_target]
        return ex

    def embed(ex):
        xs = []
        for kind, ids in ex.parts + [("t", ex.target)]:
            if not ids:
                continue
            if kind == "t":
                xs.append(base(torch.tensor(ids, device=a.device)))
            elif a.mode == "t4":
                xs.append(emb(ids).to(torch.bfloat16))
            else:
                xs.append(emb.weight[torch.tensor(ids, device=a.device)].to(torch.bfloat16))
        return torch.cat(xs)

    def teacher_ctx():
        return model.disable_adapter() if use_lora else torch.no_grad()

    def losses(batch):
        xs = [embed(ex) for ex in batch]
        T = max(x.shape[0] for x in xs)
        X = torch.zeros(len(xs), T, xs[0].shape[1], device=a.device, dtype=torch.bfloat16)
        M = torch.zeros(len(xs), T, device=a.device, dtype=torch.long)
        for i, x in enumerate(xs):
            X[i, : x.shape[0]], M[i, : x.shape[0]] = x, 1
        use_dist = bool(layers and a.lam)
        out = model(inputs_embeds=X, attention_mask=M, output_hidden_states=use_dist, use_cache=False)
        num, den = 0.0, 0
        for i, ex in enumerate(batch):
            P, n = ex.n_prompt, len(ex.target)
            num = num + F.cross_entropy(out.logits[i, P - 1: P - 1 + n].float(),
                                        torch.tensor(ex.target, device=a.device), reduction="sum")
            den += n
        res = {"lm": num / den, "dist": torch.zeros((), device=a.device)}
        n_pairs = sum(len(ex.pairs) for ex in batch)
        if not (use_dist and n_pairs):
            return res, n_pairs
        Tt = max(len(ex.teacher) for ex in batch)
        ids = torch.full((len(batch), Tt), tok.pad_token_id or 0, device=a.device)
        mt = torch.zeros_like(ids)
        for i, ex in enumerate(batch):
            ids[i, : len(ex.teacher)] = torch.tensor(ex.teacher, device=a.device)
            mt[i, : len(ex.teacher)] = 1
        with torch.no_grad(), teacher_ctx():
            th = model(input_ids=ids, attention_mask=mt, output_hidden_states=True, use_cache=False).hidden_states
        bi = torch.tensor([i for i, ex in enumerate(batch) for _ in ex.pairs], device=a.device)
        sp = torch.tensor([s for ex in batch for s, _ in ex.pairs], device=a.device)
        tp = torch.tensor([t for ex in batch for _, t in ex.pairs], device=a.device)
        dist = 0.0
        for L in layers:
            hs, ht = out.hidden_states[L][bi, sp].float(), th[L][bi, tp].float()
            dist = dist + ((hs - ht).pow(2).sum(-1) / ht.pow(2).sum(-1).clamp(min=1e-6)).mean()
        res["dist"] = dist / len(layers)
        return res, n_pairs

    groups = []
    if emb is not None:
        groups.append({"params": [p for p in emb.parameters() if p.requires_grad], "lr": a.lr})
    if use_lora:
        groups.append({"params": [p for n, p in model.named_parameters() if p.requires_grad and "lora_" in n],
                       "lr": a.lora_lr})
    params = [p for gr in groups for p in gr["params"]]
    log["trainable_params"] = sum(p.numel() for p in params)
    opt = torch.optim.AdamW(groups, weight_decay=0.0)

    def lr_at(s):
        if s < a.warmup:
            return (s + 1) / a.warmup
        return 0.5 * (1 + math.cos(math.pi * (s - a.warmup) / max(1, a.steps - a.warmup)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)

    def trainable_state():
        st = {}
        if emb is not None:
            st["emb"] = emb.state_dict()
        if use_lora:
            st["lora"] = {n: p.detach().clone() for n, p in model.named_parameters() if "lora_" in n}
        return st

    def load_trainable(st):
        if emb is not None:
            emb.load_state_dict(st["emb"])
        if use_lora:
            named = dict(model.named_parameters())
            for n, v in st["lora"].items():
                named[n].data.copy_(v)

    step, history = 0, []
    ck = f"{a.out}/ckpt.pt"
    if os.path.exists(ck):
        st = torch.load(ck, map_location=a.device, weights_only=False)
        load_trainable(st["train"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        step, history = st["step"], st["history"]
        log.update(st.get("log_extra", {}))
        random.setstate(st["py_rng"])
        torch.set_rng_state(st["torch_rng"].cpu())
        print(f"resumed at step {step}", flush=True)

    @torch.no_grad()
    def evaluate():
        res = {}
        for name, rows, fn in (("dev_transcription", dev, ex_tr), ("dev_qa", qa_dev, ex_qa)):
            acc, n = {}, 0
            for k in range(0, len(rows), 8):
                r_, _ = losses([fn(r) for r in rows[k: k + 8]])
                for key, v in r_.items():
                    acc[key] = acc.get(key, 0.0) + float(v)
                n += 1
            res[name] = {key: round(v / n, 4) for key, v in acc.items()}
        return res

    if step == 0:
        r0 = evaluate()
        history.append({"step": 0, **r0})
        print("step 0", r0, flush=True)
    rng = random.Random(a.seed * 1000 + step)
    t0 = time.time()
    n_qa = round(a.batch * a.qa_share)
    while step < a.steps:
        nz = rng if a.train_noise > 0 else None
        batch = [ex_qa(r, nz) for r in rng.sample(qa_tr, n_qa)] + [ex_tr(r, nz) for r in rng.sample(tr, a.batch - n_qa)]
        res, n_pairs = losses(batch)
        loss = res["lm"] + a.lam * res["dist"]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0).item()
        opt.step()
        sched.step()
        step += 1
        if step % 25 == 0:
            print(f"step {step} lm {res['lm'].item():.4f} dist {float(res['dist']):.4f} pairs {n_pairs} "
                  f"gn {gn:.3f} {time.time() - t0:.0f}s", flush=True)
        if step % a.eval_every == 0 or step == a.steps:
            r = evaluate()
            history.append({"step": step, "train_lm": round(res["lm"].item(), 4),
                            "train_dist": round(float(res["dist"]), 4), **r})
            print(f"step {step}", r, flush=True)
        if step % a.save_every == 0 or step == a.steps:
            torch.save({"train": trainable_state(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "step": step, "history": history, "py_rng": random.getstate(),
                        "torch_rng": torch.get_rng_state(),
                        "log_extra": {k: log[k] for k in ("t4_fit",) if k in log}}, ck + ".tmp")
            os.replace(ck + ".tmp", ck)
            rng = random.Random(a.seed * 1000 + step)

    if a.mode == "t4":
        torch.save({"model": emb.state_dict(), "config": emb.config}, f"{a.out}/encoder.pt")
    if a.mode == "lora":
        torch.save(emb.weight.detach().float().cpu(), f"{a.out}/table.pt")
    if use_lora:
        model.save_pretrained(f"{a.out}/adapter")
    h1 = base_hash(model)
    assert h1 == h0, "base weights changed"
    log.update(history=history, base_hash_end=h1, base_unchanged=True, steps=step,
               seconds=round(time.time() - t0, 1), slurm_job=os.environ.get("SLURM_JOB_ID"),
               command="python " + " ".join(sys.argv),
               git_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip())
    json.dump(log, open(f"{a.out}/train_log.json", "w"), indent=1)
    print("done", json.dumps(history[-1]), flush=True)


if __name__ == "__main__":
    main()
