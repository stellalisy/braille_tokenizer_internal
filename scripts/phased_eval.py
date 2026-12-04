"""Phase D evaluation: GSM8K test answered with the braille output head (frozen model + stage-1 input).

Greedy decoding over the joint print + braille vocabulary (brltok.output_head), batched with a KV
cache, thinking off. Conditions (Unicode BrailleBench prompts):
  en_g   print question, answer in Grade g braille (EN-G{g})
  g_g    braille question read by the stage-1 table, answer in Grade g braille (G{g}-G{g})
  en_en  print question, answer in English (EN-EN), head active: print accuracy check
  en_en_nohead  the same with the braille head switched off (the frozen model alone, same harness)
Scoring:
  bt      braille runs back-translated with liblouis (print runs kept), then BrailleBench extraction and
          math_verify on the print text (primary)
  bb      BrailleBench braille-output scoring of the output as Braille ASCII (extract the boxed braille
          answer, back-translate, compare); comparable to the stock EN-G / G-G rows
Validity: share of braille runs whose back-translation has no undefined-cell escape, and share whose
back-translation forward-translates to the same cells (round trip). Braille share: share of visible
output tokens that are braille. Saves per batch; resumes.

    python scripts/phased_eval.py --run exp/phaseD/g1_s0 --conds en_g,g_g,en_en
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time

import torch

sys.path.insert(0, ".")
from brltok import translate                                       # noqa: E402
from brltok.bridge import param_hash                               # noqa: E402
from brltok.cells import normalize, to_ascii                       # noqa: E402
from brltok.output_head import BrailleHead, joint_logits, render   # noqa: E402
from brltok.splice import Braille, build, ph, split_placeholders   # noqa: E402
from brltok.tokenizers import RuleUnitTokenizer                    # noqa: E402

ESC = re.compile(r"\\\d+/")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="phased_train output dir (head.pt)")
    ap.add_argument("--conds", default="en_g,g_g,en_en")
    ap.add_argument("--inputs", default="data/phaseA")
    ap.add_argument("--data", default="data/phaseB")
    ap.add_argument("--bb", default=os.path.expandvars("$BRL_SCRATCH/ext/braillebench"))
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--revision", default="70d244cc86ccca08cf5af4e1e306ecf908b1ad5e")
    ap.add_argument("--max-new", type=int, default=2048)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default=None, help="default <run>/eval")
    a = ap.parse_args()
    out_dir = a.out or f"{a.run}/eval"
    os.makedirs(out_dir, exist_ok=True)
    dev_ = "cuda"
    sys.path.insert(0, os.path.join(a.bb, "src"))
    import evaluate_braille as bb
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model, revision=a.revision)
    model = AutoModelForCausalLM.from_pretrained(a.model, revision=a.revision, torch_dtype=torch.bfloat16).to(dev_)
    model.eval()
    h0 = param_hash(model)
    hd = torch.load(f"{a.run}/head.pt", map_location="cpu")
    g = hd["grade"]
    btok = RuleUnitTokenizer.load(f"{a.data}/tok/g{g}_t3.json")
    table = torch.load(f"{hd['stage1']}/table.pt", map_location="cpu")
    head = BrailleHead(table)
    head.map.weight.data.copy_(hd["map"])
    head.bias.data.copy_(hd["bias"])
    head = head.to(dev_).eval()
    tab_bf = table.to(dev_, torch.bfloat16)
    n_print = model.lm_head.weight.shape[0]
    base = model.get_input_embeddings()
    eos_id = tok.convert_tokens_to_ids("<|im_end|>")

    def chat(p):
        return tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)

    def prompt_parts(cond, r):
        if cond == "g_g":
            rec = {"braille_question": ph(0), "question": ph(0), "braille_choices": []}
            p = chat(bb.make_braille_prompt("gsm8k", rec, bb.CONFIGS[f"G{g}-G{g}"], "unicode"))
            segs = split_placeholders(p, [Braille(normalize(r["braille_question"]))])
        else:
            cfg = f"EN-G{g}" if cond == "en_g" else "EN-EN"
            segs = [chat(bb.make_braille_prompt("gsm8k", {"question": r["question"]}, bb.CONFIGS[cfg], "unicode"))]
        return build(segs, tok, btok).parts

    def emb_ids(ids):
        t = torch.tensor(ids, device=dev_)
        isb = t >= n_print
        e = base(t.clamp(max=n_print - 1))
        if isb.any():
            e[isb] = tab_bf[t[isb] - n_print]
        return e

    @torch.no_grad()
    def generate(parts_list, use_head=True):
        xs = []
        for parts in parts_list:
            xs.append(torch.cat([base(torch.tensor(i, device=dev_)) if k == "t" else tab_bf[torch.tensor(i, device=dev_)]
                                 for k, i in parts]))
        B, T = len(xs), max(x.shape[0] for x in xs)
        X = torch.zeros(B, T, xs[0].shape[1], device=dev_, dtype=torch.bfloat16)
        M = torch.zeros(B, T, device=dev_, dtype=torch.long)
        for i, x in enumerate(xs):                  # left padding
            X[i, T - x.shape[0]:], M[i, T - x.shape[0]:] = x, 1
        pos = (M.cumsum(1) - 1).clamp(min=0)
        out = model.model(inputs_embeds=X, attention_mask=M, position_ids=pos, use_cache=True)
        cache, h = out.past_key_values, out.last_hidden_state[:, -1]
        gen = [[] for _ in range(B)]
        done = torch.zeros(B, dtype=torch.bool, device=dev_)
        last = pos[:, -1]
        for _ in range(a.max_new):
            nxt = (joint_logits(h, model.lm_head, head) if use_head else model.lm_head(h)).argmax(-1)
            for i in range(B):
                if not done[i]:
                    gen[i].append(int(nxt[i]))
            done |= nxt == eos_id
            if done.all():
                break
            M = torch.cat([M, torch.ones(B, 1, device=dev_, dtype=torch.long)], 1)
            last = last + 1
            out = model.model(inputs_embeds=emb_ids(nxt.tolist()).unsqueeze(1), attention_mask=M,
                              position_ids=last.unsqueeze(1), past_key_values=cache, use_cache=True)
            cache, h = out.past_key_values, out.last_hidden_state[:, -1]
        return gen

    res_path = f"{out_dir}/result.json"
    results = json.load(open(res_path)) if os.path.exists(res_path) else {}
    for cond in a.conds.split(","):
        src = f"g{g}_unicode_p0" if cond == "g_g" else "print"
        recs = [json.loads(l) for l in open(f"{a.inputs}/gsm8k/{src}.jsonl", encoding="utf8")][: a.limit]
        detail = f"{out_dir}/{cond}_details.jsonl"
        seen = {json.loads(l)["i"] for l in open(detail, encoding="utf8")} if os.path.exists(detail) else set()
        todo = [i for i in range(len(recs)) if i not in seen]
        parts = {i: prompt_parts(cond, recs[i]) for i in todo}
        todo.sort(key=lambda i: sum(len(x) for _, x in parts[i]))
        t0 = time.time()
        for s in range(0, len(todo), a.batch):
            idx = todo[s: s + a.batch]
            gens = generate([parts[i] for i in idx], use_head=cond != "en_en_nohead")
            with open(detail, "a", encoding="utf8") as f:
                for i, ids in zip(idx, gens):
                    trunc = not ids or ids[-1] != eos_id
                    if ids and ids[-1] == eos_id:
                        ids = ids[:-1]
                    rd = render(ids, n_print, tok, btok, back=translate.back, grade=g)
                    gold = bb.get_gold_answers(recs[i], "gsm8k")
                    m_bt = bb.compute_metrics(bb.extract_answer(rd["print"]), gold, "gsm8k")
                    row = {"i": i, "gold": gold, "print_view": rd["print"], "braille_view": rd["braille"],
                           "braille_share": rd["braille_share"], "truncated": trunc, "n_tokens": len(ids),
                           "bt": m_bt}
                    if not cond.startswith("en_en"):
                        asc = to_ascii(rd["braille"])
                        pb = bb.extract_answer(asc, braille_output=True)
                        row["bb"] = bb.compute_braille_output_metrics(pb, gold, f"grade{g}", "gsm8k", "ascii")
                        bts = [translate.back(run, g) for run in rd["runs"]]
                        row["runs"] = len(bts)
                        row["runs_no_escape"] = sum(not ESC.search(x) for x in bts)
                        row["runs_round_trip"] = sum(" ".join(normalize(translate.forward_string(x, g)).split())
                                                     == " ".join(run.split()) for x, run in zip(bts, rd["runs"]))
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(cond, f"{min(s + a.batch, len(todo))}/{len(todo)}", f"{time.time() - t0:.0f}s", flush=True)
        rows = [json.loads(l) for l in open(detail, encoding="utf8")]
        n = len(rows)
        summ = {"n": n, "bt_math_verify": round(100 * sum(r["bt"]["math_verify"] for r in rows) / n, 2),
                "braille_share": round(100 * sum(r["braille_share"] for r in rows) / n, 2),
                "truncated": sum(r["truncated"] for r in rows),
                "mean_tokens": round(sum(r["n_tokens"] for r in rows) / n, 1)}
        if not cond.startswith("en_en"):
            nr = sum(r["runs"] for r in rows)
            summ.update(bb_math_verify=round(100 * sum(r["bb"].get("math_verify", 0) for r in rows) / n, 2),
                        bb_wrote_english=round(100 * sum(r["bb"]["wrote_english"] for r in rows) / n, 2),
                        runs_no_escape=round(100 * sum(r["runs_no_escape"] for r in rows) / max(1, nr), 2),
                        runs_round_trip=round(100 * sum(r["runs_round_trip"] for r in rows) / max(1, nr), 2))
        results[cond] = summ
        print(cond, summ, flush=True)
        json.dump(results, open(res_path, "w"), indent=1)
    h1 = param_hash(model)
    assert h1 == h0
    import louis
    json.dump({"command": "python " + " ".join(sys.argv), "base_hash": h0, "base_hash_end": h1,
               "max_new": a.max_new, "liblouis": louis.version(), "slurm_job": os.environ.get("SLURM_JOB_ID"),
               "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()},
              open(f"{out_dir}/config.json", "w"), indent=1)


if __name__ == "__main__":
    main()
