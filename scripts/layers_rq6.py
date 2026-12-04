"""RQ6: where do braille words meet their print twins inside the frozen model?

For dev sentences (data/phaseB/dev.jsonl, braille and print word counts equal) the model reads the same
user turn twice, once with the sentence in braille and once in print:

    The following request is written in Grade g ... Respond to it in plain English.\\n\\n<sentence>

(chat template, thinking off). For every word, the hidden state at the last position of the braille word
is paired with the hidden state at the last token of the same print word, per layer. Braille inputs:
  stock_ascii    stock Qwen3-1.7B, Braille ASCII through its own tokenizer
  stock_unicode  stock Qwen3-1.7B, Unicode braille through its own tokenizer
  t3e2           Phase B transplant (rule units, E2 table), exp/phaseB/train/g{g}_t3_e2_s0
  stageA         Stage A word encoder, soft mixes of print embeddings (exp/vocab/g{g}_a_s0)
  v2             revision 2 word encoder (exp/vocab/v2/g{g}_scratch_local_nonw_mix)
Per layer (0 = embedding output): mean cosine of matched pairs and of random pairs (raw, and with each
side centered by its own mean over words), retrieval@1 (is the matched print state the nearest of all
print states, centered cosine), and logit lens (final norm + output head) at braille word ends: share
whose top-1 / top-10 tokens include the word's first print token. The print twin gets the same lens
numbers as a reference.

    python scripts/layers_rq6.py --grade 1 --out exp/layers
"""
import argparse
import json
import os
import random
import subprocess
import sys
import time

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")

GRADE_NAME = {1: "Grade 1 (uncontracted)", 2: "Grade 2 (contracted)"}
FMT_NAME = {"unicode": "Unicode Braille characters", "ascii": "Braille ASCII notation"}


def user_turn(grade, fmt, content):
    return (f"The following request is written in {GRADE_NAME[grade]} {FMT_NAME[fmt]}. "
            f"Respond to it in plain English.\n\n{content}")


def word_end_tokens(offsets, start, text):
    """Token index holding the last character of each whitespace word of text, which starts at char start."""
    import re
    out = []
    for m in re.finditer(r"\S+", text):
        c = start + m.end() - 1
        t = next((i for i, (a, b) in enumerate(offsets) if a <= c < b), None)
        out.append(t)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grade", type=int, required=True)
    ap.add_argument("--n", type=int, default=300, help="dev sentences")
    ap.add_argument("--max-words", type=int, default=40)
    ap.add_argument("--conditions", default="stock_ascii,stock_unicode,t3e2,stageA,v2")
    ap.add_argument("--out", default="exp/layers")
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--revision", default="70d244cc86ccca08cf5af4e1e306ecf908b1ad5e")
    ap.add_argument("--data", default="data/phaseB")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from brltok import translate
    from brltok.cells import normalize, to_ascii
    from brltok.splice import braille_word_end_tokens
    from brltok.tokenizers import RuleUnitTokenizer
    from brltok.vocab_encoder import load_encoder, span_words

    t0 = time.time()
    g = a.grade
    tok = AutoTokenizer.from_pretrained(a.model, revision=a.revision)
    model = AutoModelForCausalLM.from_pretrained(a.model, revision=a.revision, torch_dtype=torch.bfloat16).cuda().eval()
    E = model.get_input_embeddings().weight
    norm, head = model.model.norm, model.lm_head
    L = model.config.num_hidden_layers

    def chat(p):
        return tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)

    rows = []
    for line in open(f"{a.data}/dev.jsonl", encoding="utf8"):
        r = json.loads(line)
        b = normalize(r[f"g{g}"])
        words = r["text"].split()
        if len(span_words(b)) == len(words) and len(words) <= a.max_words:
            rows.append((b, r["text"]))
        if len(rows) >= a.n:
            break

    def prefix_suffix(fmt):
        mark = ""
        s = chat(user_turn(g, fmt, mark))
        i = s.index(mark)
        return s[:i], s[i + 1:]

    @torch.no_grad()
    def states(emb):
        out = model(inputs_embeds=emb[None].to("cuda", torch.bfloat16), output_hidden_states=True)
        return [h[0].float() for h in out.hidden_states]          # L+1 x [T, D]

    def lens_hits(hs, pos, targets):
        """per layer: (top1 hits, top10 hits) over positions."""
        res = []
        for li, h in enumerate(hs):
            x = h[pos]
            if li < L:
                x = norm(x.to(torch.bfloat16)).float()
            lg = head(x.to(torch.bfloat16)).float()
            top = lg.topk(10, -1).indices.cpu()
            t1 = sum(int(top[k, 0].item() in tg) for k, tg in enumerate(targets))
            t10 = sum(int(any(v in tg for v in top[k].tolist())) for k, tg in enumerate(targets))
            res.append((t1, t10))
        return res

    def targets_of(text):
        out = []
        for w in text.split():
            out.append({tok(" " + w, add_special_tokens=False)["input_ids"][0], tok(w, add_special_tokens=False)["input_ids"][0]})
        return out

    # print twins (shared by all conditions): states at print word ends
    pre_u, suf_u = prefix_suffix("unicode")
    print_cache = []
    pl = [[0, 0] for _ in range(L + 1)]
    npw = 0
    for b, text in rows:
        s = pre_u + text + suf_u
        enc = tok(s, add_special_tokens=False, return_offsets_mapping=True)
        ends = word_end_tokens(enc["offset_mapping"], len(pre_u), text)
        hs = states(E[torch.tensor(enc["input_ids"], device="cuda")])
        ok = [k for k, e in enumerate(ends) if e is not None]
        hits = lens_hits(hs, [ends[k] for k in ok], [targets_of(text)[k] for k in ok])
        for li, (t1, t10) in enumerate(hits):
            pl[li][0] += t1
            pl[li][1] += t10
        npw += len(ok)
        print_cache.append((ends, [h.to("cpu", torch.bfloat16) for h in hs], enc["input_ids"]))

    rt3 = RuleUnitTokenizer.load(f"{a.data}/tok/g{g}_t3.json")
    table = None
    encs = {}
    res = {"grade": g, "n_sentences": len(rows), "layers": L + 1, "conditions": {}}

    res["print_lens_top1"] = [round(100 * x[0] / npw, 2) for x in pl]
    res["print_lens_top10"] = [round(100 * x[1] / npw, 2) for x in pl]
    print("print lens done", f"{time.time() - t0:.0f}s", flush=True)

    for cond in a.conditions.split(","):
        Bv = [[] for _ in range(L + 1)]
        Pv = [[] for _ in range(L + 1)]
        lens = [[0, 0] for _ in range(L + 1)]
        nw = skipped = 0
        for (b, text), (pends, phs, _) in zip(rows, print_cache):
            tg = targets_of(text)
            if cond.startswith("stock"):
                fmt = cond.split("_")[1]
                pre, suf = prefix_suffix(fmt)
                content = to_ascii(b) if fmt == "ascii" else b.replace(" ", "⠀")
                s = pre + content + suf
                enc = tok(s, add_special_tokens=False, return_offsets_mapping=True)
                bends = word_end_tokens(enc["offset_mapping"], len(pre), content.replace("⠀", " "))
                emb = E[torch.tensor(enc["input_ids"], device="cuda")]
            elif cond == "t3e2":
                if table is None:
                    table = torch.load(f"exp/phaseB/train/g{g}_t3_e2_s0/table.pt").to("cuda", torch.bfloat16)
                pi = tok(pre_u.rstrip(" "), add_special_tokens=False)["input_ids"]
                si = tok(suf_u, add_special_tokens=False)["input_ids"]
                bi = rt3.encode(b)
                we = braille_word_end_tokens(rt3, b, bi)
                if we is None:
                    skipped += 1
                    continue
                bends = [len(pi) + e for e in we]
                emb = torch.cat([E[torch.tensor(pi, device="cuda")], table[torch.tensor(bi, device="cuda")],
                                 E[torch.tensor(si, device="cuda")]])
            else:
                if cond not in encs:
                    path = {"stageA": f"exp/vocab/g{g}_a_s0/encoder.pt",
                            "v2": f"exp/vocab/v2/g{g}_scratch_local_nonw_mix/encoder.pt"}[cond]
                    encs[cond] = load_encoder(path, E.detach().float(), device="cuda")
                pi = tok(pre_u.rstrip(" "), add_special_tokens=False)["input_ids"]
                si = tok(suf_u, add_special_tokens=False)["input_ids"]
                vec, _, _, lens_w = encs[cond].decode([b])[0]
                cs, bends = 0, []
                for n in lens_w:
                    cs += n
                    bends.append(len(pi) + cs - 1)
                emb = torch.cat([E[torch.tensor(pi, device="cuda")], vec.to("cuda", torch.bfloat16),
                                 E[torch.tensor(si, device="cuda")]])
            if len(bends) != len(pends):
                skipped += 1
                continue
            hs = states(emb)
            ok = [k for k in range(len(pends)) if pends[k] is not None and bends[k] is not None]
            for li in range(L + 1):
                Bv[li].append(hs[li][[bends[k] for k in ok]].cpu())
                Pv[li].append(phs[li][[pends[k] for k in ok]].float())
            hits = lens_hits(hs, [bends[k] for k in ok], [tg[k] for k in ok])
            for li, (t1, t10) in enumerate(hits):
                lens[li][0] += t1
                lens[li][1] += t10
            nw += len(ok)
        rng = random.Random(a.seed)
        perm = list(range(nw))
        rng.shuffle(perm)
        perm = torch.tensor(perm)
        out = {k: [] for k in ("cos", "cos_random", "cos_centered", "cos_centered_random", "retrieval_at1",
                               "lens_top1", "lens_top10")}
        for li in range(L + 1):
            B = torch.cat(Bv[li]).cuda()
            P = torch.cat(Pv[li]).cuda()
            out["cos"].append(round(F.cosine_similarity(B, P).mean().item(), 4))
            out["cos_random"].append(round(F.cosine_similarity(B, P[perm.cuda()]).mean().item(), 4))
            Bc, Pc = B - B.mean(0), P - P.mean(0)
            out["cos_centered"].append(round(F.cosine_similarity(Bc, Pc).mean().item(), 4))
            out["cos_centered_random"].append(round(F.cosine_similarity(Bc, Pc[perm.cuda()]).mean().item(), 4))
            Bn, Pn = F.normalize(Bc, dim=-1), F.normalize(Pc, dim=-1)
            hit = 0
            for s in range(0, len(Bn), 2048):
                sim = Bn[s:s + 2048] @ Pn.T
                hit += (sim.argmax(-1) == torch.arange(s, min(s + 2048, len(Bn)), device="cuda")).sum().item()
            out["retrieval_at1"].append(round(100 * hit / len(Bn), 2))
            out["lens_top1"].append(round(100 * lens[li][0] / nw, 2))
            out["lens_top10"].append(round(100 * lens[li][1] / nw, 2))
        out.update(words=nw, sentences_skipped=skipped)
        res["conditions"][cond] = out
        print(cond, "words", nw, "skipped", skipped, "cos_c", out["cos_centered"][::7], "ret", out["retrieval_at1"][::7],
              "lens1", out["lens_top1"][::7], f"{time.time() - t0:.0f}s", flush=True)
        for c in list(encs):
            if c != cond:
                del encs[c]
        torch.cuda.empty_cache()
    res.update(model=a.model, revision=a.revision, liblouis=translate.version(), seed=a.seed,
               user_turn=user_turn(g, "unicode", "<sentence>"), command="python " + " ".join(sys.argv),
               git_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
               slurm_job=os.environ.get("SLURM_JOB_ID"), seconds=round(time.time() - t0))
    os.makedirs(a.out, exist_ok=True)
    json.dump(res, open(f"{a.out}/rq6_g{g}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
