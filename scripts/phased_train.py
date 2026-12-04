"""Phase D (outline stage 3): train braille output tokens for a frozen model with a stage-1 braille input.

The model, its print head and the stage-1 input table (T3 E2) are frozen; only the braille head of
brltok.output_head (a linear map tying output vectors to the input table, plus a bias) is trained.
The body runs without gradients: the trainable parameters sit after the final norm.

Five example types, mixed per batch (QA types in turn, transcription types in turn):
  p2b   print to braille:   "Print: " + sentence + "\\nBraille:"  ->  braille of the sentence + "\\n"
  en_g  print question, braille answer: BrailleBench EN-G{g} prompt (Unicode) -> the frozen model's own
        print answer to the print question, written in braille line by line, then <|im_end|>
  g_g   braille to braille: BrailleBench G{g}-G{g} prompt with the question (and choices) as braille
        spans read by the stage-1 table -> the same braille answer
  en_en print question, print answer (EN-EN) -> the frozen model's own print answer
  b2p   braille to print (stage-1 transcription): "Braille: " + braille + "\\nPrint:" -> " " + sentence
The two print-target types keep the head from taking over print answers (print accuracy unchanged).
Braille targets are liblouis Grade g forward translations (line breaks stay print tokens). Loss: cross-entropy
over the joint print + braille vocabulary at every target position.

    python scripts/phased_train.py --grade 1 --stage1 exp/phaseB/train/g1_t3_e2_s0 --out exp/phaseD/g1_s0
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
from brltok import translate                                       # noqa: E402
from brltok.bridge import freeze, param_hash                       # noqa: E402
from brltok.cells import normalize                                 # noqa: E402
from brltok.output_head import BrailleHead, braille_target, joint_logits, to_joint   # noqa: E402
from brltok.splice import Braille, build, ph, split_placeholders   # noqa: E402
from brltok.tokenizers import RuleUnitTokenizer                    # noqa: E402


def fwd(text, g):
    return normalize(translate.forward_string(text, g))


def qa_prompt(bb, chat, ds, g, r, braille_in):
    """Segments of the EN-G{g} (print question) or G{g}-G{g} (braille spans) prompt, Unicode format."""
    if not braille_in:
        rec = {"question": r["question"], "choices": r.get("choices", [])}
        return [chat(bb.make_braille_prompt(ds, rec, bb.CONFIGS[f"EN-G{g}"], "unicode"))]
    q = r.get(f"g{g}_question") or r["braille_question"]
    ch = r.get(f"g{g}_choices") or r.get("braille_choices") or []
    rec = {"braille_question": ph(0), "question": ph(0), "braille_choices": [ph(i + 1) for i in range(len(ch))]}
    prompt = chat(bb.make_braille_prompt(ds, rec, bb.CONFIGS[f"G{g}-G{g}"], "unicode"))
    return split_placeholders(prompt, [Braille(normalize(q))] + [Braille(normalize(c)) for c in ch])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grade", type=int, required=True)
    ap.add_argument("--stage1", required=True, help="stage-1 run dir with table.pt (T3)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", default="data/phaseB")
    ap.add_argument("--qa", default="data/phaseB/qa")
    ap.add_argument("--bb", default=os.path.expandvars("$BRL_SCRATCH/ext/braillebench"))
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--revision", default="70d244cc86ccca08cf5af4e1e306ecf908b1ad5e")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--qa-share", type=float, default=0.5, help="share of QA examples (split EN-G / G-G)")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--max-target", type=int, default=1024)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--save-every", type=int, default=250)
    ap.add_argument("--n-dev", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    dev_ = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(a.out, exist_ok=True)
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    sys.path.insert(0, os.path.join(a.bb, "src"))
    import evaluate_braille as bb
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model, revision=a.revision)
    model = AutoModelForCausalLM.from_pretrained(a.model, revision=a.revision, torch_dtype=torch.bfloat16).to(dev_)
    freeze(model)
    model.eval()
    h0 = param_hash(model)
    g = a.grade
    btok = RuleUnitTokenizer.load(f"{a.data}/tok/g{g}_t3.json")
    table = torch.load(f"{a.stage1}/table.pt", map_location="cpu")
    assert table.shape[0] == btok.vocab_size
    table_hash = param_hash(torch.nn.ParameterDict({"t": torch.nn.Parameter(table, requires_grad=False)}))
    tab_bf = table.to(dev_, torch.bfloat16)
    head = BrailleHead(table).to(dev_)
    n_print = model.lm_head.weight.shape[0]
    base = model.get_input_embeddings()
    eos = "<|im_end|>"

    def chat(p):
        return tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)

    def make(kind, r):
        """(prompt parts, joint target ids)."""
        if kind == "p2b":
            ex = build(["Print: " + r["text"] + "\nBraille:"], tok, btok)
            tgt = [("b", i) for i in btok.encode(normalize(r[f"g{g}"]))] + \
                  [("t", i) for i in tok("\n", add_special_tokens=False)["input_ids"]]
        elif kind == "b2p":
            ex = build(["Braille: ", Braille(normalize(r[f"g{g}"])), "\nPrint:"], tok, btok)
            tgt = [("t", i) for i in tok(" " + r["text"], add_special_tokens=False)["input_ids"]]
        elif kind == "en_en":
            rec = {"question": r["question"], "choices": r.get("choices", [])}
            ex = build([chat(bb.make_braille_prompt(r["ds"], rec, bb.CONFIGS["EN-EN"], None))], tok, btok)
            tgt = [("t", i) for i in tok(r["response"] + eos, add_special_tokens=False)["input_ids"]]
        else:
            ex = build(qa_prompt(bb, chat, r["ds"], g, r, kind == "g_g"), tok, btok)
            tgt = braille_target(r["response"].split("\n"), btok, tok, g, fwd, end=eos)
        return ex.parts, to_joint(tgt, n_print)[: a.max_target]

    def embed(parts, tgt):
        xs = []
        for kind, ids in parts:
            t = torch.tensor(ids, device=dev_)
            xs.append(base(t) if kind == "t" else tab_bf[t])
        P = sum(x.shape[0] for x in xs)
        t = torch.tensor(tgt[:-1], device=dev_)
        if len(t):
            isb = t >= n_print
            e = base(t.clamp(max=n_print - 1))
            e[isb] = tab_bf[t[isb] - n_print]
            xs.append(e)
        return torch.cat(xs), P

    def losses(batch):
        xs = [embed(p, t) for p, t in batch]
        T = max(x.shape[0] for x, _ in xs)
        X = torch.zeros(len(xs), T, xs[0][0].shape[1], device=dev_, dtype=torch.bfloat16)
        M = torch.zeros(len(xs), T, device=dev_, dtype=torch.long)
        for i, (x, _) in enumerate(xs):
            X[i, : x.shape[0]], M[i, : x.shape[0]] = x, 1
        with torch.no_grad():
            hs = model.model(inputs_embeds=X, attention_mask=M, use_cache=False).last_hidden_state
        num, den, ok, okb, nb, predb, npr, leak = 0.0, 0, 0, 0, 0, 0, 0, 0
        for i, ((_, P), (_, tgt)) in enumerate(zip(xs, batch)):
            n = len(tgt)
            z = joint_logits(hs[i, P - 1: P - 1 + n], model.lm_head, head)
            y = torch.tensor(tgt, device=dev_)
            num = num + F.cross_entropy(z, y, reduction="sum")
            den += n
            pr = z.argmax(-1)
            ok += (pr == y).sum().item()
            isb = y >= n_print
            nb += isb.sum().item()
            okb += (pr[isb] == y[isb]).sum().item()
            predb += (pr[isb] >= n_print).sum().item()
            npr += (~isb).sum().item()
            leak += (pr[~isb] >= n_print).sum().item()
        m = {"acc": ok / den}
        if nb:
            m.update(braille_acc=okb / nb, braille_mode=predb / nb)
        if npr:
            m["print_leak"] = leak / npr
        return num / den, m

    tr = [json.loads(l) for l in open(f"{a.data}/train.jsonl", encoding="utf8")]
    dev = [json.loads(l) for l in open(f"{a.data}/dev.jsonl", encoding="utf8")][: a.n_dev]
    qa_tr = [json.loads(l) for l in open(f"{a.qa}/train.jsonl", encoding="utf8")]
    qa_dev = [json.loads(l) for l in open(f"{a.qa}/dev.jsonl", encoding="utf8")]
    qa_dev = [r for r in qa_dev if r["ds"] == "gsm8k"][: a.n_dev // 2] + \
             [r for r in qa_dev if r["ds"] == "commonsenseqa"][: a.n_dev // 2]
    dev_sets = {"p2b": [make("p2b", r) for r in dev], "b2p": [make("b2p", r) for r in dev],
                "en_g": [make("en_g", r) for r in qa_dev], "g_g": [make("g_g", r) for r in qa_dev],
                "en_en": [make("en_en", r) for r in qa_dev]}

    opt = torch.optim.AdamW(head.parameters(), lr=a.lr, weight_decay=0.0)

    def lr_at(s):
        if s < a.warmup:
            return (s + 1) / a.warmup
        return 0.5 * (1 + math.cos(math.pi * (s - a.warmup) / max(1, a.steps - a.warmup)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    step, history = 0, []
    ck = f"{a.out}/ckpt.pt"
    if os.path.exists(ck):
        st = torch.load(ck, map_location=dev_, weights_only=False)
        head.load_state_dict(st["head"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        step, history = st["step"], st["history"]
        print(f"resumed at step {step}", flush=True)

    @torch.no_grad()
    def evaluate():
        out = {}
        for name, exs in dev_sets.items():
            tot, agg, nbat = 0.0, {}, 0
            for k in range(0, len(exs), 8):
                l, m = losses(exs[k: k + 8])
                tot += l.item()
                for key, v in m.items():
                    agg[key] = agg.get(key, 0.0) + v
                nbat += 1
            out[name] = {"ce": round(tot / nbat, 4), **{key: round(v / nbat, 4) for key, v in agg.items()}}
        return out

    if step == 0:
        r0 = evaluate()
        history.append({"step": 0, **r0})
        print("step 0", r0, flush=True)
    rng = random.Random(a.seed * 1000 + step)
    n_qa = round(a.batch * a.qa_share)
    t0 = time.time()
    while step < a.steps:
        batch = [make(("en_g", "g_g", "en_en")[(step + k) % 3], r) for k, r in enumerate(rng.sample(qa_tr, n_qa))] + \
                [make(("p2b", "b2p")[(step + k) % 2], r) for k, r in enumerate(rng.sample(tr, a.batch - n_qa))]
        loss, m = losses(batch)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0).item()
        opt.step()
        sched.step()
        step += 1
        if step % 25 == 0:
            print(f"step {step} loss {loss.item():.4f} braille_acc {m.get('braille_acc', 0):.3f} "
                  f"mode {m.get('braille_mode', 0):.3f} leak {m.get('print_leak', 0):.3f} gn {gn:.3f} "
                  f"{time.time() - t0:.0f}s", flush=True)
        if step % a.eval_every == 0 or step == a.steps:
            r = evaluate()
            history.append({"step": step, "train_loss": round(loss.item(), 4), **r})
            print(f"step {step}", r, flush=True)
        if step % a.save_every == 0 or step == a.steps:
            torch.save({"head": head.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "step": step, "history": history}, ck + ".tmp")
            os.replace(ck + ".tmp", ck)
            rng = random.Random(a.seed * 1000 + step)
    torch.save({"map": head.map.weight.detach().cpu(), "bias": head.bias.detach().cpu(),
                "stage1": a.stage1, "grade": g, "n_print": n_print}, f"{a.out}/head.pt")
    h1 = param_hash(model)
    assert h1 == h0, "base model changed"
    import louis
    json.dump({"args": vars(a), "history": history, "base_hash": h0, "base_hash_end": h1, "base_unchanged": True,
               "stage1_table_hash": table_hash, "trainable_params": sum(p.numel() for p in head.parameters()),
               "steps": step, "seconds": round(time.time() - t0, 1), "liblouis": louis.version(),
               "slurm_job": os.environ.get("SLURM_JOB_ID"), "command": "python " + " ".join(sys.argv),
               "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()},
              open(f"{a.out}/train_log.json", "w"), indent=1)
    print("done", json.dumps(history[-1]), flush=True)


if __name__ == "__main__":
    main()
