"""Build the Chinese human-evaluation ranking materials (print sheets + embosser files).

Each item: one test sentence shown as fully tone-marked braille, and the texts three systems produced
from the 10%-tone braille of the same sentence: our reader, the fine-tuned Qwen3-1.7B (LoRA) and the
Vision-Braille mT5 model. Identical texts are shown once. Annotators rank the texts (1 = best, ties
allowed). All three annotators judge the same sentences; item order and candidate order are shuffled
per annotator. Sentences are sampled at random from test complete sentences of --min-chars to --max-chars
characters where the reader and the fine-tuned model differ.

Print page p and embossed page p of a set hold the same items; every embossed page starts with
"set-page" in braille digits and every item starts with its number.

Usage (repo root, CPU only):
  /usr/bin/python3 scripts/zh_human_eval_rank_build.py --out exp/human_eval/zh_rank
Writes set_{1,2,3}.html (print sheets, one .page div per A4 page), set_{1,2,3}.brf (Braille ASCII,
CRLF, form feed between pages), set_{1,2,3}_braille.txt (the same pages in Unicode braille), set_{1,2,3}_braille_print.html (the same pages as ink dots),
instructions.html, coordinator.html, answers_entry.csv and key.json (system identities; keep away
from annotators)."""
import argparse, json, os, random, html, csv, itertools, difflib, re
ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--max-chars", type=int, default=36)
ap.add_argument("--min-chars", type=int, default=16)
ap.add_argument("--items", type=int, default=36)
ap.add_argument("--cells", type=int, default=30, help="cells per embossed line")
ap.add_argument("--lines", type=int, default=25, help="lines per embossed page")
ap.add_argument("--per-page", type=int, default=3)
a = ap.parse_args()
def L(f): return {json.loads(l)["id"]: json.loads(l) for l in open(f)}
FILES = {"reader": "exp/zh/beam/k64/test_10per_Qwen3-1.7B_reader+channel+braille+llm.jsonl",
         "lora": "exp/zh/lora/q1.7b_ascii_12k/test_10per.jsonl",
         "vb_mt5": "exp/zh/baselines/vb_mt5_test_10per.jsonl"}
data = L("data/zh/test.jsonl"); out_ = {s: L(f) for s, f in FILES.items()}
BRF = " A1B'K2L@CIF/MSP\"E3H9O6R^DJG>NTQ,*5<-U8V.%[$+X!&;:4\\0Z7(_?W]#Y)="
assert len(BRF) == 64 and BRF[0x3C] == "#" and BRF[0x24] == "-" and BRF[1] == "A"
DIG = {"1":0x01,"2":0x03,"3":0x09,"4":0x19,"5":0x11,"6":0x0B,"7":0x1B,"8":0x13,"9":0x0A,"0":0x1A}
def num(n): return "\u283c" + "".join(chr(0x2800 + DIG[d]) for d in str(n))
def to_brf(s):
    assert all(c == " " or 0x2800 <= ord(c) <= 0x283F for c in s), s
    return "".join(BRF[ord(c) - 0x2800] if c != " " else " " for c in s)
TONES = set("\u2801\u2802\u2804\u2806")
def wrap(text, width):
    """Fill lines of at most `width` cells. Break at spaces; inside a long word break only after a
    tone cell, which ends a syllable. Continuation lines are indented two cells."""
    units = []  # (chunk, needs_space_before)
    for w in text.split():
        chunks, cur = [], ""
        for j, c in enumerate(w):
            cur += c
            if c in TONES and not (j and w[j - 1] == "\u2810") and j + 1 < len(w): chunks.append(cur); cur = ""
        if cur: chunks.append(cur)
        units += [(ch, n == 0) for n, ch in enumerate(chunks)]
    lines, cur = [], ""
    for ch, sp in units:
        add = (" " if sp and cur.strip() else "") + ch
        if len(cur) + len(add) > width: lines.append(cur); cur = "  " + ch
        else: cur += add
        assert len(cur) <= width, (cur, width)
    if cur.strip(): lines.append(cur)
    return lines
def dots(lines, cell=4.3, dot=1.65, line=6.4, r=0.55):
    """Dot picture of braille lines as inline SVG (mm units): raised dots black, no placeholders."""
    w = max(len(x) for x in lines) * cell; h = len(lines) * line
    cs = []
    for y, ln in enumerate(lines):
        for x, c in enumerate(ln):
            v = ord(c) - 0x2800 if c != " " else 0
            for b in range(6):
                if v >> b & 1: cs.append(f"<circle cx='{x * cell + 0.9 + (b // 3) * dot:.2f}' cy='{y * line + 1.2 + (b % 3) * dot:.2f}' r='{r}'/>")
    return f"<svg xmlns='http://www.w3.org/2000/svg' width='{w:.1f}mm' height='{h:.1f}mm' viewBox='0 0 {w:.1f} {h:.1f}'>{''.join(cs)}</svg>"
FW = {",": "，", "(": "（", ")": "）", ":": "：", ";": "；", "?": "？", "!": "！"}
def show(t):
    """Text as shown to annotators: ASCII punctuation made full-width (not between digits), so that
    punctuation width does not identify a system."""
    o = []
    for j, c in enumerate(t):
        between_digits = 0 < j < len(t) - 1 and t[j - 1].isdigit() and t[j + 1].isdigit()
        o.append(FW[c] if c in FW and not between_digits else c)
    return "".join(o).strip()
ids = sorted(data)
def complete(t):
    """A whole sentence: starts with a character (or an opening quote), ends with sentence-final
    punctuation, quotes and brackets balanced, no bracketed fragment."""
    return bool(re.match(r"^[“《]?[\u4e00-\u9fff]", t) and re.search(r"[。！？][”』」]?$", t)
                and t.count("“") == t.count("”") and t.count("（") == t.count("）") and t.count("《") == t.count("》")
                and not re.search(r"[\[\]()（）]", t))
def marked(t, others):
    """HTML of t with the characters that are not shared with every other candidate underlined."""
    keep = None
    for o in others:
        m = set()
        for blk in difflib.SequenceMatcher(None, t, o, autojunk=False).get_matching_blocks(): m.update(range(blk.a, blk.a + blk.size))
        keep = m if keep is None else keep & m
    keep = keep if keep is not None else set(range(len(t)))
    return "".join(html.escape(c) if j in keep else f"<span class=d>{html.escape(c)}</span>" for j, c in enumerate(t))
ok = lambda i: a.min_chars <= len(data[i]["zh"]) <= a.max_chars and complete(data[i]["zh"])
differ = [i for i in ids if ok(i) and show(out_["reader"][i]["hyp"]) != show(out_["lora"][i]["hyp"])]
random.Random(a.seed).shuffle(differ)
chosen = differ[:a.items]
gold = lambda i: data[i]["zh"]
stats = {"test": len(ids), "length_ok": sum(ok(i) for i in ids), "differ": len(differ), "items": len(chosen),
         "chosen_reader_exact": sum(out_["reader"][i]["hyp"] == gold(i) for i in chosen),
         "chosen_lora_exact": sum(out_["lora"][i]["hyp"] == gold(i) for i in chosen),
         "chosen_vb_exact": sum(out_["vb_mt5"][i]["hyp"] == gold(i) for i in chosen),
         "two_candidate_items": 0}
os.makedirs(a.out, exist_ok=True)
key = {"seed": a.seed, "files": FILES, "braille_shown": "data/zh/test.jsonl field 'full' (full tone)",
       "cells_per_line": a.cells, "lines_per_page": a.lines, "items_per_page": a.per_page, "sets": {}}
CSS = """@page{size:A4;margin:12mm 14mm}*{box-sizing:border-box}
body{font-family:'PingFang SC','Songti SC','Noto Sans CJK SC','Microsoft YaHei',sans-serif;color:#000;margin:0}
.page{page-break-after:always}
.hd{display:flex;justify-content:space-between;align-items:center;border-bottom:2px solid #000;padding-bottom:2mm;font-size:12.5pt;font-weight:bold}
.id{font-size:10.5pt;margin-top:1.5mm}
.item{border-bottom:1px solid #777;padding:2.5mm 0 2mm;display:flex;gap:3mm;page-break-inside:avoid}
.item:last-child{border-bottom:0}.n{font-size:20pt;font-weight:bold;width:11mm;flex:none;line-height:1}
.body{flex:1}.br{margin:0 0 1.5mm}
.c{display:flex;align-items:center;gap:3mm;font-size:14.5pt;margin:1.1mm 0}
.d{font-weight:bold;text-decoration:underline;text-decoration-thickness:1.6px;text-underline-offset:2.5px}
.box{width:9mm;height:9mm;border:1.6px solid #000;flex:none}.l{font-weight:bold;width:6mm;flex:none}
"""
for k in range(1, 4):
    order = chosen[:]; random.Random(f"{a.seed}|order|{k}").shuffle(order)
    rows = []
    perms = (list(itertools.permutations(range(3))) * (len(order) // 6 + 1))[:len(order)]
    random.Random(f"{a.seed}|perm|{k}").shuffle(perms)
    for n, i in enumerate(order, 1):
        groups = {}
        for s in FILES: groups.setdefault(show(out_[s][i]["hyp"]), []).append(s)
        cands = list(groups.items())
        if len(cands) == 3: cands = [cands[j] for j in perms[n - 1]]   # positions balanced over the set
        else: random.Random(f"{a.seed}|cand|{k}|{i}").shuffle(cands)
        blines = wrap(num(n) + " " + data[i]["full"].strip(), a.cells)
        rows.append({"n": n, "id": i, "gold": gold(i), "raw": {s: out_[s][i]["hyp"] for s in FILES}, "braille_lines": blines,
                     "candidates": [{"letter": "ABC"[j], "systems": sy, "text": t} for j, (t, sy) in enumerate(cands)]})
    if k == 1: stats["two_candidate_items"] = sum(len(r["candidates"]) == 2 for r in rows)
    pages = [rows[p:p + a.per_page] for p in range(0, len(rows), a.per_page)]
    brf, uni, htm = [], [], []
    for p, page in enumerate(pages, 1):
        head = f"{num(k)}\u2824{num(p)}"
        lines = [head, ""]
        for r in page: lines += r["braille_lines"] + [""]
        lines = lines[:-1]
        assert len(lines) <= a.lines, (k, p, len(lines))
        assert all(len(x) <= a.cells for x in lines)
        uni.append("\n".join(lines)); brf.append("\r\n".join(to_brf(x) for x in lines))
        it = ""
        for r in page:
            cs = "".join(f"<div class=c><div class=box></div><div class=l>{c['letter']}</div><div>{marked(c['text'], [o['text'] for o in r['candidates'] if o is not c])}</div></div>" for c in r["candidates"])
            it += f"<div class=item><div class=n>{r['n']}</div><div class=body><div class=br>{dots(r['braille_lines'])}</div>{cs}</div></div>"
        idline = "<div class=id>编号 / ID：______________　　日期 / Date：______________</div>" if p == 1 else ""
        htm.append(f"<div class=page><div class=hd><span>第 {k} 套 · 第 {p} 页（共 {len(pages)} 页）　Set {k} · Page {p} of {len(pages)}</span>{dots([head])}</div>{idline}{it}</div>")
    # ink copy of the embossed pages at standard braille size (6 mm cells, 10 mm lines), as a fallback
    ink = "".join(f"<div class=pg><div class=ft>第 {k} 套 · 第 {p} 页　Set {k} · Page {p} of {len(pages)}（盲文点字打印版 / braille printed as dots）</div>{dots(u.split(chr(10)), cell=6.0, dot=2.5, line=10.0, r=0.75)}</div>" for p, u in enumerate(uni, 1))
    open(f"{a.out}/set_{k}_braille_print.html", "w").write("<!doctype html><meta charset=utf-8><title>Set %d braille</title><style>@page{size:A4;margin:14mm 15mm}body{margin:0;font-family:'PingFang SC',sans-serif}.pg{page-break-after:always}.ft{font-size:9pt;color:#444;margin-bottom:5mm}</style>%s" % (k, ink))
    open(f"{a.out}/set_{k}.brf", "w", newline="").write("\r\n\f".join(brf) + "\r\n")
    open(f"{a.out}/set_{k}_braille.txt", "w").write("\n\f\n".join(uni) + "\n")
    open(f"{a.out}/set_{k}.html", "w").write(f"<!doctype html><meta charset=utf-8><title>Set {k}</title><style>{CSS}</style>{''.join(htm)}")
    key["sets"][str(k)] = [{kk: v for kk, v in r.items() if kk != "braille_lines"} | {"page": (r["n"] - 1) // a.per_page + 1} for r in rows]
    stats[f"set{k}_pages"] = len(pages); stats[f"set{k}_max_lines"] = max(len(u.split("\n")) for u in uni)
key["stats"] = stats
json.dump(key, open(f"{a.out}/key.json", "w"), ensure_ascii=False, indent=1)
DOC_CSS = """@page{size:A4;margin:14mm 16mm}body{font-family:'PingFang SC','Songti SC','Noto Sans CJK SC','Microsoft YaHei',sans-serif;font-size:10.8pt;line-height:1.42;color:#000}
h1{font-size:16pt;margin:0 0 2mm}h2{font-size:12pt;margin:3.2mm 0 1mm;border-bottom:1px solid #000}p,li{margin:0.8mm 0}ul,ol{margin:1mm 0;padding-left:6mm}svg{vertical-align:middle}.en{page-break-before:always}
table{border-collapse:collapse;margin:2mm 0}td,th{border:1px solid #000;padding:0.8mm 4mm;text-align:center}td.t{text-align:left}
.b{font-family:'Apple Braille','Segoe UI Symbol','DejaVu Sans',sans-serif}code{font-family:Menlo,Consolas,monospace;font-size:11pt}"""
EX = """<table><tr><th>{h1}</th><th>A</th><th>B</th><th>C</th></tr>
<tr><td class=t>{r1}</td><td>1</td><td>2</td><td>3</td></tr><tr><td class=t>{r2}</td><td>1</td><td>1</td><td>3</td></tr>
<tr><td class=t>{r3}</td><td>1</td><td>2</td><td>2</td></tr><tr><td class=t>{r4}</td><td>1</td><td>1</td><td>1</td></tr></table>"""
N = a.items; NP = len(key["sets"]["1"]) // a.per_page + (len(key["sets"]["1"]) % a.per_page > 0)
INSTR = f"""<!doctype html><meta charset=utf-8><title>Instructions</title><style>{DOC_CSS}</style>
<h1>盲文阅读评估：说明</h1>
<p>感谢您参加。本次任务共 {N} 题，大约需要一小时，中途可以休息。请独立完成，不要与其他人讨论，也不要查阅资料。</p>
<h2>您拿到的材料</h2>
<ul><li><b>盲文册</b>（凸点纸，{NP} 页）和<b>文字册</b>（普通打印纸，{NP} 页）。两册的页码和题号完全对应。</li>
<li>盲文册每页第一行是“套号-页码”，例如 {dots([num(1) + chr(0x2824) + num(3)])} 表示第 1 套第 3 页。每道题以题号开头。文字册每页右上角印有同样的盲文页码。</li>
<li>文字册每题上方的点字图与盲文册内容相同，换行位置也相同。您可以摸读盲文册，也可以看点字图。</li></ul>
<h2>每一题怎么做</h2>
<ol><li>阅读这一题的盲文句子（带声调的现行盲文）。</li>
<li>阅读文字册上这一题的三段汉字 A、B、C。它们是三种不同方法把这句盲文转成汉字的结果。</li>
<li>判断哪一段汉字<b>最准确地表达了这句盲文的内容</b>，在每段前面的方框里用笔写上名次：<b>1 表示最好</b>，2 其次，3 最差。</li></ol>
<h2>可以并列</h2>
<p>如果两段或三段一样好（或一样差），请写相同的数字。只有在您确实分不出好坏时才并列。例如：</p>
{EX.format(h1="情况", r1="三段各不相同，A 最好，C 最差", r2="A 和 B 一样好，C 较差", r3="A 最好，B 和 C 一样差", r4="三段一样好")}
<h2>判断标准</h2>
<ul><li>以盲文为准：看汉字是否忠实于盲文所写的字词，而不是哪一段读起来更通顺。</li>
<li>错字越少越好。改变意思的错误（人名、地名、数字、词语写错）比标点或格式上的差别更严重。</li>
<li>加粗并带下划线的字是几段汉字之间<b>不同</b>的地方，方便您比较；它们不一定是错的，请对照盲文判断。</li>
<li>个别题目只有两段汉字，只需填两个方框。</li>
<li>每个方框都要填。如果某一题盲文读不清楚，请尽力判断，并在题号旁边写一个“?”。</li></ul>
<div class=en><h1>Braille reading evaluation: instructions</h1>
<p>Thank you for taking part. There are {N} items and the task takes about one hour; you may take breaks. Please work on your own, without discussing the items with others or looking anything up.</p>
<h2>What you have</h2>
<ul><li>A <b>braille booklet</b> (embossed, {NP} pages) and a <b>print booklet</b> (ordinary paper, {NP} pages). Page numbers and item numbers match exactly between the two.</li>
<li>The first line of every braille page is "set-page", for example {dots([num(1) + chr(0x2824) + num(3)])} means set 1, page 3. Every item begins with its number. The same braille page number is printed at the top right of each print page.</li>
<li>The dot picture above the texts of each item in the print booklet shows the same braille as the embossed page, with the same line breaks. You may read the embossed booklet by touch or read the dot picture.</li></ul>
<h2>For each item</h2>
<ol><li>Read the braille sentence (Current Chinese Braille with tone marks).</li>
<li>Read the three Chinese texts A, B and C for that item in the print booklet. They are the outputs of three different methods for turning this braille into Chinese characters.</li>
<li>Decide which text <b>most accurately says what the braille says</b>, and write a rank in the box in front of each text with a pen: <b>1 is the best</b>, then 2, and 3 is the worst.</li></ol>
<h2>Ties are allowed</h2>
<p>If two or all three texts are equally good (or equally bad), give them the same number. Use a tie only when you really cannot say which is better. Examples:</p>
{EX.format(h1="Situation", r1="All different: A best, C worst", r2="A and B equally good, C worse", r3="A best, B and C equally bad", r4="All three equally good")}
<h2>How to judge</h2>
<ul><li>Judge against the braille: is the text faithful to the words written in braille? Do not judge which text simply reads more smoothly.</li>
<li>Fewer wrong characters is better. Errors that change the meaning (a wrong name, place, number or word) are more serious than differences in punctuation or formatting.</li>
<li>Bold underlined characters mark where the texts <b>differ from each other</b>, to make comparing easier. They are not necessarily wrong; check them against the braille.</li>
<li>A few items have only two texts; fill in two boxes.</li>
<li>Fill in every box. If the braille of an item is hard to read, do your best and write a "?" next to the item number.</li></ul></div>"""
open(f"{a.out}/instructions.html", "w").write(INSTR)
COORD = f"""<!doctype html><meta charset=utf-8><title>Coordinator guide</title><style>{DOC_CSS}body{{font-size:10pt;line-height:1.36}}</style>
<h1>协调人指南：打印与装订</h1>
<h2>文件</h2>
<table><tr><th>文件</th><th>用途</th><th>份数</th></tr>
<tr><td class=t><code>set_1.brf</code>、<code>set_2.brf</code>、<code>set_3.brf</code></td><td class=t>盲文刻印文件，每套 {NP} 页</td><td>各 1 份</td></tr>
<tr><td class=t><code>set_1.pdf</code>、<code>set_2.pdf</code>、<code>set_3.pdf</code></td><td class=t>文字册，A4 单面打印，每套 {NP} 页</td><td>各 1 份</td></tr>
<tr><td class=t><code>set_N_braille_print.pdf</code></td><td class=t>备用：盲文册的普通纸点字打印版（无法刻印时使用），每套 {NP} 页</td><td>需要时各 1 份</td></tr>
<tr><td class=t><code>instructions.pdf</code></td><td class=t>给标注者的说明（中文、英文各一页）</td><td>3 份</td></tr></table>
<p>三套题目相同，但题目顺序和 A/B/C 的顺序不同，因此每位标注者使用<b>同一套号</b>的盲文册和文字册，不能混用。</p>
<h2>刻印盲文</h2>
<ul><li><code>.brf</code> 文件已经是盲文（Braille ASCII，北美六点对照表），请<b>逐方刻印，不要再经过汉盲翻译软件</b>，否则声调和分词会被改变。</li>
<li>版面：每行最多 {a.cells} 方，每页最多 {a.lines} 行；文件中用换页符分页，每套正好 {NP} 页。单面刻印。</li>
<li>如果刻印店不能使用 <code>.brf</code>，<code>set_N_braille.txt</code> 是相同内容的 Unicode 盲文；如需其他格式或每行方数不同，请告诉我们。</li>
<li>请先刻印第 1 套第 1 页，与 <code>set_1.pdf</code> 第 1 页的点字图逐行比对，确认一致后再刻印其余部分。</li></ul>
<h2>如何把盲文页和文字页对应起来</h2>
<ol><li>盲文每页第一行是“套号-页码”（如 {dots([num(2) + chr(0x2824) + num(5)])} = 第 2 套第 5 页），文字册每页右上角印有相同的点字，左上角有文字页码。盲文页第 p 页与文字页第 p 页是相同的 {a.per_page} 道题，每道题以题号开头。</li>
<li>每刻印出一页，请用铅笔在该页右下角写上“套号-页码”（如 2-5），方便明眼人整理。</li>
<li>每套装订成<b>两本</b>：盲文册按页码 1 到 {NP} 排好，左上角装订；文字册同样排好，左上角装订。标注时两本并排摆放，同步翻页。</li>
<li>把同一套的盲文册、文字册和一份说明放进一个文件袋，袋上写“第 N 套”。</li></ol>
<h2>标注当天</h2>
<ul><li>先请标注者阅读说明（或读给他们听），再开始。每人一套，独立完成，约一小时。</li>
<li>名次用笔直接写在文字册的方框里。请在第 1 页填写编号（不必写真实姓名）和日期。</li>
<li>结束后请把三本文字册扫描或拍照发回；也可以把名次录入 <code>answers_entry.csv</code>。盲文册不必寄回。</li></ul>
<div class=en><h1>Coordinator guide: printing and assembly</h1>
<h2>Files</h2>
<table><tr><th>File</th><th>What it is</th><th>Copies</th></tr>
<tr><td class=t><code>set_1.brf</code>, <code>set_2.brf</code>, <code>set_3.brf</code></td><td class=t>Embosser files, {NP} pages per set</td><td>1 each</td></tr>
<tr><td class=t><code>set_1.pdf</code>, <code>set_2.pdf</code>, <code>set_3.pdf</code></td><td class=t>Print booklets, A4 single-sided, {NP} pages per set</td><td>1 each</td></tr>
<tr><td class=t><code>set_N_braille_print.pdf</code></td><td class=t>Fallback: the braille booklet printed as dots on plain paper, {NP} pages per set, for use if embossing is not possible</td><td>1 each if needed</td></tr>
<tr><td class=t><code>instructions.pdf</code></td><td class=t>Instructions for annotators (one page Chinese, one page English)</td><td>3</td></tr></table>
<p>The three sets contain the same sentences, but the item order and the A/B/C order differ. Each annotator must use the braille booklet and the print booklet with the <b>same set number</b>.</p>
<h2>Embossing</h2>
<ul><li>The <code>.brf</code> files are already braille (Braille ASCII, North American six-dot table). Emboss them <b>cell for cell, without running them through Chinese braille translation software</b>, which would change the tone marks and word spacing.</li>
<li>Layout: at most {a.cells} cells per line and {a.lines} lines per page; pages are separated by form feeds and each set is exactly {NP} pages. Emboss single-sided.</li>
<li>If the shop cannot take <code>.brf</code>, <code>set_N_braille.txt</code> holds the same pages as Unicode braille. Tell us if another format or line width is needed.</li>
<li>Emboss set 1, page 1 first and compare it line by line with the dot pictures on page 1 of <code>set_1.pdf</code> before embossing the rest.</li></ul>
<h2>Keeping braille pages and print pages together</h2>
<ol><li>The first line of every braille page is "set-page" (for example {dots([num(2) + chr(0x2824) + num(5)])} = set 2, page 5). The same dots are printed at the top right of each print page, with the page number in print at the top left. Braille page p and print page p hold the same {a.per_page} items, and every item begins with its number.</li>
<li>As each embossed page comes out, pencil "set-page" (for example 2-5) in its bottom right corner so that sighted helpers can sort the pages.</li>
<li>Bind each set as <b>two booklets</b>: the braille pages in order 1 to {NP}, stapled at the top left, and the print pages in the same order, stapled at the top left. The annotator lays them side by side and turns the pages together.</li>
<li>Put the braille booklet, the print booklet and one copy of the instructions for a set in one folder labelled "Set N".</li></ol>
<h2>On the day</h2>
<ul><li>Have each annotator read the instructions (or read them aloud) before starting. One set per person, working alone, about one hour.</li>
<li>Ranks are written with a pen in the boxes of the print booklet. Ask each annotator to fill in an ID (no real name needed) and the date on page 1.</li>
<li>Afterwards, scan or photograph the three print booklets and send them back, or type the ranks into <code>answers_entry.csv</code>. The braille booklets do not need to be returned.</li></ul></div>"""
open(f"{a.out}/coordinator.html", "w").write(COORD)
with open(f"{a.out}/answers_entry.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["set", "annotator_id", "item", "rank_A", "rank_B", "rank_C"])
    for k in range(1, 4):
        for r in key["sets"][str(k)]: w.writerow([k, "", r["n"], "", "", "" if len(r["candidates"]) == 3 else "-"])
print(json.dumps(stats, ensure_ascii=False))
