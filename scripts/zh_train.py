"""Train the Chinese models of the noisy-channel reader (Phase E; docs/reports/chinese.md).

  reader   braille sentence (10%-tone, word spaces) -> Chinese characters, P(y | b), a transformer
           encoder-decoder over cells (brltok/seq2seq.py, used here at sentence level); its beam gives
           the candidate sentences
  cell_lm  the braille prior P(c): causal cell LM over full-tone braille (liblouis zhcn-g1 forward of
           the training Chinese)
Seeded; checkpoints <out>/ckpt.pt every --eval-every steps and resumes from it; final <out>/model.pt
and <out>/train_log.json.

    python scripts/zh_train.py --task reader --out exp/zh/reader
    python scripts/zh_train.py --task cell_lm --out exp/zh/cell_lm --steps 20000
"""
import argparse
import json
import math
import os
import random
import subprocess
import sys
import time
from collections import Counter

import torch

sys.path.insert(0, ".")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["reader", "cell_lm"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", default="data/zh")
    ap.add_argument("--steps", type=int, default=50000)
    ap.add_argument("--batch", type=int, default=96)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--warmup", type=int, default=2000)
    ap.add_argument("--d", type=int, default=512)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--eval-every", type=int, default=2500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train-noise", type=float, default=0.0,
                    help="reader: damage augmentation. Each training sentence is its full-tone or its 10%%-tone "
                         "braille (1/2 each), damaged with a mixed profile at a rate from U[0, this] "
                         "(brltok.zh_lora.damaged_train_braille), seeded per (seed, step). The final checkpoint "
                         "is kept (the dev sentences scored during training are clean).")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    from brltok.zh import cer

    tr = [json.loads(l) for l in open(f"{a.data}/train.jsonl", encoding="utf8")]
    dv = [json.loads(l) for l in open(f"{a.data}/dev.jsonl", encoding="utf8")][:300]
    if a.task == "reader":
        from brltok.seq2seq import N_CELL_IN, CharVocab, WordSeq2Seq, cell_input, save
        cnt = Counter(ch for r in tr for ch in r["zh"])
        vocab = CharVocab(sorted(c for c, n in cnt.items() if n >= 2))
        config = dict(n_in=N_CELL_IN, n_out=len(vocab.chars) + 1, d=a.d, enc_layers=a.layers, dec_layers=a.layers,
                      heads=8, max_in=400, max_out=200, dropout=0.1, cell_bits=True)
        model = WordSeq2Seq(**config).cuda()
        meta = {"chars": vocab.chars, "task": "zh_reader"}
        data = [(cell_input(r["braille"]), vocab.encode(r["zh"])) for r in tr]
        if a.train_noise > 0:
            from brltok.zh_lora import add_fulltone, damaged_train_braille
            n_full = add_fulltone(tr, a.data)
            print(f"damage augmentation: {n_full} of {len(tr)} training sentences have full-tone braille", flush=True)
            data = [(r, y) for r, (_, y) in zip(tr, data)]

        def batch_loss(batch):
            xs = [x for x, _ in batch]
            if a.train_noise > 0:
                nz = random.Random(f"zh-train-noise|{a.seed}|{step}")
                xs = [cell_input(damaged_train_braille(r, a.train_noise, nz)) for r in xs]
            ce, acc = model.loss(xs, [y for _, y in batch])
            return ce

        @torch.no_grad()
        def evaluate():
            model.eval()
            nb = model.nbest([cell_input(r["braille"]) for r in dv], k=1, batch=100)
            hyp = [vocab.decode(n[0][0]) if n else "" for n in nb]
            model.train()
            return {"dev_cer_greedy": round(cer(hyp, [r["zh"] for r in dv]), 3)}
        better = lambda m, b: a.train_noise > 0 or m["dev_cer_greedy"] < b
        key = "dev_cer_greedy"
    else:
        from brltok.cell_lm import CellLM
        config = dict(d=a.d, layers=a.layers, max_len=1024)
        model = CellLM(**config).cuda()
        meta = {"task": "zh_cell_lm"}
        data = [r["full"] for r in tr if r.get("full")]

        def batch_loss(batch):
            return model.loss(batch)

        @torch.no_grad()
        def evaluate():
            model.eval()
            texts = [r["full"] for r in dv]
            lp = model.score(texts)
            model.train()
            return {"dev_bits_per_cell": round(-sum(lp) / sum(len(t) + 1 for t in texts) / math.log(2), 4)}
        better = lambda m, b: m["dev_bits_per_cell"] < b
        key = "dev_bits_per_cell"
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{a.task}: {n_params / 1e6:.1f}M params, {len(data)} training items", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / a.warmup if s < a.warmup else
        0.5 * (1 + math.cos(math.pi * (s - a.warmup) / max(1, a.steps - a.warmup))))
    step, history, best = 0, [], float("inf")
    ck = f"{a.out}/ckpt.pt"
    if os.path.exists(ck):
        st = torch.load(ck, map_location="cuda", weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        step, history, best = st["step"], st["history"], st["best"]
        print(f"resumed at step {step}", flush=True)
    rng = random.Random(a.seed * 1000 + step)
    t0 = time.time()
    model.train()
    while step < a.steps:
        batch = rng.sample(data, a.batch)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = batch_loss(batch)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        step += 1
        if step % 200 == 0:
            print(f"step {step} loss {loss.item():.4f} {time.time() - t0:.0f}s", flush=True)
        if step % a.eval_every == 0 or step == a.steps:
            m = evaluate()
            history.append({"step": step, "train_loss": round(loss.item(), 4), **m})
            print(history[-1], flush=True)
            if better(m, best):
                best = m[key]
                if a.task == "reader":
                    save(f"{a.out}/model.pt", model, config, meta)
                else:
                    torch.save({"model": model.state_dict(), "config": config}, f"{a.out}/model.pt")
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "step": step, "history": history, "best": best}, ck + ".tmp")
            os.replace(ck + ".tmp", ck)
            rng = random.Random(a.seed * 1000 + step)
    json.dump({"args": vars(a), "config": config, "params": n_params, "history": history, f"best_{key}": best,
               "data_manifest": json.load(open(f"{a.data}/manifest.json")),
               "command": "python " + " ".join(sys.argv),
               "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
               "slurm_job": os.environ.get("SLURM_JOB_ID")}, open(f"{a.out}/train_log.json", "w"), indent=1)
    print("done", key, best, flush=True)


if __name__ == "__main__":
    main()
