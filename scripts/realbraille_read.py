"""Read real braille text (pairs from scripts/realbraille_nls.py) with every reader and score against the
print, per pair, so bootstrap intervals can be computed later.

Conditions (each pair's braille):
  human      the human-produced braille as published
  human_o10  the same with 10% simulated OCR-profile noise (brltok.noise.braille_noise, seed
             "realbraille|<id>"), i.e. real braille through a simulated recognizer
  liblouis   liblouis forward translation of the print (the synthetic braille our test sets use), for
             comparison with the human braille of the same text
Readers: liblouis back-translation; revision 2 token reader (word-local soft encoder, greedy top
reading, as in scripts/realimg/realimg_score.py); revision 3 noisy-channel decoder (top reading,
per-word and joint with the dev-tuned "both" setting of --dev, Qwen3-1.7B as print prior). Paragraphs
are cut into chunks of --chunk braille words; each chunk is one decoding item (the dev tuning used
single sentences). Score: scripts/realimg/realimg_score.score (word alignment, lowercased, letters,
digits and apostrophes kept).

    python scripts/realbraille_read.py --pairs exp/realbraille/nls_pairs.jsonl --grade 2 \
        --nc-root exp/nc/g2 --dev exp/nc/g2/dev/e123_Qwen3-1.7B.json \
        --rev2 exp/vocab/v2/g2_scratch_local_nonw_mix --out exp/realbraille/nls_read_qwen.jsonl
"""
import argparse
import json
import os
import random
import subprocess
import sys
import time

import torch

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")
sys.path.insert(0, "scripts/realimg")


def chunks(braille, n):
    ws = braille.split()
    return [" ".join(ws[i:i + n]) for i in range(0, len(ws), n)] or [""]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--grade", type=int, default=2)
    ap.add_argument("--nc-root", required=True)
    ap.add_argument("--dev", required=True)
    ap.add_argument("--rev2", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--chunk", type=int, default=40)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--conds", default="human,human_o10,liblouis")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    from brltok import translate
    from brltok.cells import normalize
    from brltok.channel import Channel
    from brltok.nc_decode import Weights, decode, top_picks
    from brltok.nc_pipeline import LLMScorer, Pipeline, use_channel
    from brltok.noise import braille_noise
    from brltok.vocab_encoder import load_encoder
    from nc_dev import likelihoods
    from realimg_score import score
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    pairs = [json.loads(l) for l in open(a.pairs, encoding="utf8")][: a.limit]
    g = a.grade
    # revision 2 reader
    qwen, rev = "Qwen/Qwen3-1.7B", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
    tok = AutoTokenizer.from_pretrained(qwen, revision=rev)
    m = AutoModelForCausalLM.from_pretrained(qwen, revision=rev, torch_dtype=torch.bfloat16)
    emb = m.get_input_embeddings().weight.detach().float()
    del m
    enc = load_encoder(f"{a.rev2}/encoder.pt", emb, device="cuda").eval()

    def rev2_read(braille):
        out = []
        for c in chunks(braille, a.chunk):
            if not c.strip():
                continue
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                _, ids, _, lens = enc.decode([c])[0]
            k = 0
            for n in lens:
                out.append(tok.decode(ids[k: k + n]).strip())
                k += n
        return " ".join(out)

    def lou_read(braille):
        try:
            return " ".join(translate.back(braille, g).split())
        except Exception:
            return ""

    # revision 3 decoder
    dev = json.load(open(a.dev))
    cfg = dev["best"]["both"]
    key, r, p, ch = likelihoods()[cfg.split("|")[0]]
    wt = dev["table"][cfg]["weights"]
    W = Weights(r=wt["s"] * r, p=wt["s"] * p, ch=wt["s"] * ch, br=wt["br"], llm=wt["llm"])
    eps = float(key[3:]) if key else 0.1
    pipe = Pipeline(a.nc_root, k=dev["k"], tau=dev["tau"])
    assert pipe.grade == g
    llm = LLMScorer(dev["llm"], dev["llm_revision"], 0.5 if "Llama" in dev["llm"] else 0.35)

    inputs = {}
    for c in a.conds.split(","):
        for x in pairs:
            if c == "human":
                b = x["braille"]
            elif c == "human_o10":
                b = normalize(braille_noise(x["braille"], 0.10, random.Random(f"realbraille|{x['id']}"), "ocr"))
            elif c == "liblouis":
                b = x["liblouis_forward"]
            else:
                raise ValueError(c)
            inputs[(c, x["id"])] = b
    keys = list(inputs)
    items = [[normalize(ck)] for k in keys for ck in chunks(inputs[k], a.chunk)]
    owner = [k for k in keys for _ in chunks(inputs[k], a.chunk)]
    built = pipe.build(items, {"mix": Channel("mix", eps)})
    use_channel(built, "mix")
    picks = {"nc_top": top_picks(built)}
    picks["nc_pw"], _ = decode(built, W, pipe.braille_score, llm, rounds=1)
    picks["nc_joint"], nr = decode(built, W, pipe.braille_score, llm, rounds=a.rounds)
    nc_text = {name: {} for name in picks}
    for name, pk in picks.items():
        for k, item, pi in zip(owner, built, pk):
            t = " ".join(w.cands[j].y for w, j in zip(item[0], pi[0]))
            nc_text[name][k] = (nc_text[name].get(k, "") + " " + t).strip()
    print(f"decoded {len(items)} chunks in {time.time() - t0:.0f}s", flush=True)

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    tot = {}
    with open(a.out, "w", encoding="utf8") as f:
        for (c, pid), b in inputs.items():
            x = next(y for y in pairs if y["id"] == pid)
            reads = {"liblouis": lou_read(b), "token_r2": rev2_read(b),
                     **{name: nc_text[name][(c, pid)] for name in nc_text}}
            sc = {name: score(t, x["print"]) for name, t in reads.items()}
            for name, s in sc.items():
                v = tot.setdefault(f"{c}/{name}", [0, 0])
                v[0] += s[0]
                v[1] += s[1]
            f.write(json.dumps({"id": pid, "cond": c, "braille": b, "print": x["print"], "reads": reads,
                                "scores": {k: list(v) for k, v in sc.items()}}, ensure_ascii=False) + "\n")
    summ = {k: round(100 * v[0] / max(1, v[1]), 2) for k, v in sorted(tot.items())}
    for k, v in summ.items():
        print(k, v, flush=True)
    json.dump({"word_acc": summ, "pairs": len(pairs), "label_words": sum(len(x["print"].split()) for x in pairs),
               "config": cfg, "llm": dev["llm"], "chunk": a.chunk, "joint_rounds": nr, "liblouis": translate.version(),
               "command": "python " + " ".join(sys.argv),
               "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
               "slurm_job": os.environ.get("SLURM_JOB_ID"), "seconds": round(time.time() - t0)},
              open(a.out.replace(".jsonl", "_summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
