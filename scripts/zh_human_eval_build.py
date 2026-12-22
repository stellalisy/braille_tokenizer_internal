"""Build the Chinese pairwise human-evaluation sheets.

Each item: one test braille sentence (10% of tones kept) and two candidate texts, our reader's and the
fine-tuned Qwen3-1.7B LoRA's, in random order with systems hidden. Items are sampled at random from the
test sentences where the two outputs differ (gold at most --max-chars characters). 30 items are shared
by all three annotators and 20 more are unique to each; 5 catch items per annotator pair the reference
with the back-translation-free worst baseline (Vision-Braille mT5) to check attention.

Usage (repo root, CPU only):
  /usr/bin/python3 scripts/zh_human_eval_build.py --out exp/human_eval/zh_pairwise
Writes annotator_{1,2,3}.html (dot pictures + candidates), annotator_{1,2,3}_braille.txt (Unicode
braille, one numbered sentence per line), annotator_{1,2,3}.brf (the same in Braille ASCII, 38 cells
per line, for an embosser), annotator_{1,2,3}_form.csv (blank answer
form) and key.json (system identities; keep away from annotators)."""
import argparse, json, os, random, html, csv
ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--max-chars", type=int, default=30)
ap.add_argument("--min-chars", type=int, default=8)
ap.add_argument("--shared", type=int, default=30)
ap.add_argument("--unique", type=int, default=20)
ap.add_argument("--catch", type=int, default=5)
a = ap.parse_args()
def L(f): return {json.loads(l)["id"]: json.loads(l) for l in open(f)}
READER = "exp/zh/beam/k64/test_10per_Qwen3-1.7B_reader+channel+braille+llm.jsonl"
LORA = "exp/zh/lora/q1.7b_ascii_12k/test_10per.jsonl"
VB = "exp/zh/baselines/vb_mt5_test_10per.jsonl"
data = L("data/zh/test.jsonl"); rd = L(READER); lo = L(LORA); vb = L(VB)
rng = random.Random(a.seed)
BRF = " A1B'K2L@CIF/MSP\"E3H9O6R^DJG>NTQ,*5<-U8V.%[$+X!&;:4\\0Z7(_?W]#Y)="
assert len(BRF) == 64
ids = sorted(data)
ok = lambda i: a.min_chars <= len(data[i]["zh"]) <= a.max_chars
differ = [i for i in ids if ok(i) and rd[i]["hyp"] != lo[i]["hyp"]]
pool_stats = {"test": len(ids), "length_ok": sum(ok(i) for i in ids), "differ": len(differ),
              "reader_right": sum(rd[i]["hyp"] == data[i]["zh"] for i in differ),
              "lora_right": sum(lo[i]["hyp"] == data[i]["zh"] for i in differ)}
rng.shuffle(differ)
need = a.shared + 3 * a.unique
assert len(differ) >= need, (len(differ), need)
shared, rest = differ[:a.shared], differ[a.shared:need]
uniq = [rest[k * a.unique:(k + 1) * a.unique] for k in range(3)]
catch_pool = [i for i in ids if ok(i) and i not in set(differ[:need]) and vb.get(i) and vb[i]["hyp"] != data[i]["zh"]
              and abs(len(vb[i]["hyp"]) - len(data[i]["zh"])) <= 2]
rng.shuffle(catch_pool)
catches = [catch_pool[k * a.catch:(k + 1) * a.catch] for k in range(3)]
os.makedirs(a.out, exist_ok=True)
key = {"seed": a.seed, "pool": pool_stats, "files": {"reader": READER, "lora": LORA, "catch_other": VB}, "annotators": {}}
CSS = """body{font-family:'PingFang SC','Noto Sans CJK SC','Microsoft YaHei',sans-serif;max-width:900px;margin:24px auto;padding:0 16px;color:#111}
.item{border-top:1px solid #999;padding:14px 0;page-break-inside:avoid}.n{font-weight:bold}
.br{font-size:30px;line-height:1.5;letter-spacing:2px;margin:8px 0;word-break:break-all}
.c{font-size:20px;margin:6px 0}.q{font-size:14px;color:#333;margin-top:8px}.box{display:inline-block;width:14px;height:14px;border:1px solid #333;margin:0 4px 0 12px;vertical-align:middle}"""
for k in range(3):
    items = [(i, "pair") for i in shared + uniq[k]] + [(i, "catch") for i in catches[k]]
    random.Random(a.seed * 100 + k).shuffle(items)
    rows, keyrows, brl = [], [], []
    for n, (i, kind) in enumerate(items, 1):
        if kind == "pair": cands = [("reader", rd[i]["hyp"]), ("lora", lo[i]["hyp"])]
        else: cands = [("gold", data[i]["zh"]), ("vb_mt5", vb[i]["hyp"])]
        random.Random(f"{a.seed}|{k}|{i}").shuffle(cands)
        keyrows.append({"n": n, "id": i, "kind": kind, "A": cands[0][0], "B": cands[1][0], "gold": data[i]["zh"],
                        "A_text": cands[0][1], "B_text": cands[1][1], "shared": i in shared})
        brl.append(f"{n}  {data[i]['braille']}")
        rows.append(f"<div class=item><div class=n>{n}</div><div class=br>{html.escape(data[i]['braille'])}</div>"
                    f"<div class=c>A：{html.escape(cands[0][1])}</div><div class=c>B：{html.escape(cands[1][1])}</div>"
                    "<div class=q>哪一个更符合这句盲文？<span class=box></span>A<span class=box></span>B<span class=box></span>一样好"
                    "　　A 是否正确？<span class=box></span>是<span class=box></span>否"
                    "　　B 是否正确？<span class=box></span>是<span class=box></span>否</div></div>")
    head = ("<h2>盲文阅读评估</h2><p>每题有一句盲文和两段文字 A、B。请先读盲文，再判断：（1）哪一段更符合这句盲文（A、B，或一样好）；"
            "（2）A 是否是这句盲文的正确读法；（3）B 是否是这句盲文的正确读法。盲文大多不标声调。</p>")
    open(f"{a.out}/annotator_{k+1}.html", "w").write(f"<!doctype html><meta charset=utf-8><title>annotator {k+1}</title><style>{CSS}</style>{head}{''.join(rows)}")
    open(f"{a.out}/annotator_{k+1}_braille.txt", "w").write("\n".join(brl) + "\n")
    # embosser file: Braille ASCII, wrapped at 38 cells, a blank line between items
    out = []
    for line in brl:
        cur = ""
        for w in "".join(BRF[ord(c) - 0x2800] if 0x2800 <= ord(c) <= 0x283F else c for c in line).split(" "):
            if cur and len(cur) + 1 + len(w) > 38: out.append(cur); cur = "  " + w
            else: cur = (cur + " " + w) if cur else w
        out += [cur, ""]
    open(f"{a.out}/annotator_{k+1}.brf", "w").write("\n".join(out))
    with open(f"{a.out}/annotator_{k+1}_form.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["n", "better (A/B/same)", "A correct (y/n)", "B correct (y/n)"])
        for r in keyrows: w.writerow([r["n"], "", "", ""])
    key["annotators"][str(k + 1)] = keyrows
json.dump(key, open(f"{a.out}/key.json", "w"), ensure_ascii=False, indent=1)
lens = [len(data[r["id"]]["zh"]) for r in key["annotators"]["1"]]
print(pool_stats, "items per annotator", len(lens), "mean chars", round(sum(lens) / len(lens), 1), "cells", round(sum(len(data[r['id']]['braille']) for r in key['annotators']['1'])/len(lens),1))
