"""Build the Chinese human-evaluation materials for damaged braille (print sheets + embosser files).

Each item is one test sentence under one damage condition (writing or OCR profile, 5 or 10% of cells,
on the fully tone-marked braille). The annotator sees
  1. the clean fully tone-marked braille of the sentence,
  2. the texts the systems produced from the DAMAGED braille: our damage-trained reader, the
     damage-trained fine-tuned Qwen3-1.7B (LoRA) and, unless --mt5 none, the released Vision-Braille mT5; identical texts
     are shown once; the annotator ranks them (1 = best, ties allowed),
  3. the damaged braille itself (marked by two full cells), and answers whether its errors look like
     errors met in real braille (yes / no / not sure).

Pool: complete test sentences of --min-chars to --max-chars characters that have a full-tone version;
each sentence gets one seeded condition; kept if the reader's and the fine-tuned model's texts under
that condition differ by at least --min-diff characters (edit distance, punctuation ignored). Groups of
--group-size items hold the same number of items of every condition. All three annotators get the same
groups and work through them in order; item order within a group and candidate positions are shuffled
per annotator.

Usage (repo root, CPU only):
  /usr/bin/python3 scripts/zh_human_eval_damage_build.py --out exp/human_eval/zh_damage \
      --reader "<path with {cond}>" --lora "<path with {cond}>"
Inputs: data/zh/damage/test_fulltone_{cond}.jsonl (scripts/zh_damage_inputs.py) and per-system
{id, gold, hyp} files. Writes set_{1,2,3}/group_NN.{html,brf}, group_NN_braille.txt, all_groups.{html,brf},
instructions.html, coordinator.html, answers_entry.csv, key.json (keep away from annotators)."""
import math, argparse, json, os, random, html, csv, itertools, difflib, re
ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--max-chars", type=int, default=36)
ap.add_argument("--min-chars", type=int, default=16)
ap.add_argument("--groups", type=int, default=10)
ap.add_argument("--group-size", type=int, default=20)
ap.add_argument("--min-diff", type=int, default=2)
ap.add_argument("--cells", type=int, default=30, help="cells per embossed line")
ap.add_argument("--lines", type=int, default=25, help="lines per embossed page")
ap.add_argument("--per-page", type=int, default=6, help="most items on a print page; print pages are packed by height")
ap.add_argument("--print-cells", type=int, default=42, help="cells per line of the dot pictures in the print booklet")
ap.add_argument("--print-mm", type=float, default=250, help="usable print height per page for items, mm")
ap.add_argument("--inputs", default="data/zh/damage")
ap.add_argument("--conds", default="w5,w10,o5,o10")
ap.add_argument("--reader", required=True, help="our reader's outputs, path with {cond} (e.g. fulltone_w5)")
ap.add_argument("--lora", required=True, help="the damage-trained LoRA's outputs, path with {cond}")
ap.add_argument("--mt5", default="exp/zh/damage/ref_vb_mt5/test_{cond}.jsonl", help="third system's outputs, or none")
ap.add_argument("--third-name", default="vb_mt5", help="key name of the third system, e.g. reader_top for the reader without the print prior")
a = ap.parse_args()
def L(f): return {json.loads(l)["id"]: json.loads(l) for l in open(f)}
FILES = {"reader": a.reader, "lora": a.lora}
if a.mt5 != "none": FILES[a.third_name] = a.mt5   # --mt5 none: two-way items, reader against the fine-tuned model
NS = len(FILES)
CONDS = a.conds.split(",")
inp = {c: L(f"{a.inputs}/test_fulltone_{c}.jsonl") for c in CONDS}
out_ = {c: {s: L(f.format(cond=f"fulltone_{c}")) for s, f in FILES.items()} for c in CONDS}
data = inp[CONDS[0]]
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
LINE_MM = 4.6
def dots(lines, cell=3.95, dot=1.42, line=LINE_MM, r=0.5):
    """Dot picture of braille lines as inline SVG (mm units): raised dots black, no placeholders."""
    w = max(len(x) for x in lines) * cell; h = len(lines) * line
    cs = []
    for y, ln in enumerate(lines):
        for x, c in enumerate(ln):
            v = ord(c) - 0x2800 if c != " " else 0
            for b in range(6):
                if v >> b & 1: cs.append(f"<circle cx='{x * cell + 0.8 + (b // 3) * dot:.2f}' cy='{y * line + 0.8 + (b % 3) * dot:.2f}' r='{r}'/>")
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
def core(t): return re.sub(r"[^\w]", "", t)
def ed(x, y):
    p = list(range(len(y) + 1))
    for i, cx in enumerate(x, 1):
        c = [i]
        for j, cy in enumerate(y, 1): c.append(min(p[j] + 1, c[-1] + 1, p[j - 1] + (cx != cy)))
        p = c
    return p[-1]
gold = lambda i: data[i]["zh"]
cond_of = {i: random.Random(f"{a.seed}|cond|{i}").choice(CONDS) for i in ids}
txt = lambda s, i: show(out_[cond_of[i]][s][i]["hyp"])
ok = lambda i: a.min_chars <= len(gold(i)) <= a.max_chars and complete(gold(i))
usable = [i for i in ids if ok(i)]
dist = {i: ed(core(txt("reader", i)), core(txt("lora", i))) for i in usable}   # characters, punctuation ignored
pool = [i for i in usable if dist[i] >= a.min_diff]
exact = lambda s, S: sum(core(txt(s, i)) == core(gold(i)) for i in S)
by = {c: [i for i in pool if cond_of[i] == c] for c in CONDS}
for c in CONDS: random.Random(f"{a.seed}|pool|{c}").shuffle(by[c])
PER = a.group_size // len(CONDS)
assert PER * len(CONDS) == a.group_size
NG = min(a.groups, min(len(v) for v in by.values()) // PER)
gids = [[i for c in CONDS for i in by[c][g * PER:(g + 1) * PER]] for g in range(NG)]
chosen = [i for g in gids for i in g]
stats = {"test_with_fulltone": len(ids), "usable_length_and_complete": len(usable),
         "differ_by_1+": sum(v >= 1 for v in dist.values()), "differ_by_2+": sum(v >= 2 for v in dist.values()),
         "differ_by_3+": sum(v >= 3 for v in dist.values()), "min_diff": a.min_diff, "pool": len(pool),
         "pool_by_condition": {c: len(v) for c, v in by.items()},
         "pool_exact": {s: exact(s, pool) for s in FILES}, "groups": NG, "group_size": a.group_size, "items": len(chosen),
         "chosen_exact": {s: exact(s, chosen) for s in FILES},
         "chosen_exact_by_condition": {c: {s: exact(s, [i for i in chosen if cond_of[i] == c]) for s in FILES} for c in CONDS}}
os.makedirs(a.out, exist_ok=True)
key = {"seed": a.seed, "files": FILES, "braille_shown": "clean: braille_clean of data/zh/damage/test_fulltone_{cond}.jsonl; damaged: its braille field",
       "cells_per_line": a.cells, "lines_per_page": a.lines, "sets": {}}
CSS = """@page{size:A4;margin:12mm 14mm}*{box-sizing:border-box}
body{font-family:'PingFang SC','Songti SC','Noto Sans CJK SC','Microsoft YaHei',sans-serif;color:#000;margin:0}
.page{page-break-after:always}
.hd{display:flex;justify-content:space-between;align-items:center;border-bottom:2px solid #000;padding-bottom:2mm;font-size:12pt;font-weight:bold}
.id{font-size:10.5pt;margin-top:1.5mm}
.item{border-bottom:1px solid #777;padding:1.2mm 0 0.8mm;display:flex;gap:2mm;page-break-inside:avoid}
.item:last-child{border-bottom:0}.n{font-size:11pt;font-weight:bold;width:11mm;flex:none;line-height:1.1;white-space:nowrap}
.body{flex:1}.br{margin:0 0 0.8mm;line-height:0}
.c{display:flex;align-items:center;gap:2.5mm;font-size:11.5pt;line-height:5mm;margin:0.4mm 0}
.d{font-weight:bold;text-decoration:underline;text-decoration-thickness:1.6px;text-underline-offset:2.5px}
.dm{margin-top:1mm;padding-top:1mm;border-top:1px dashed #555}.q{font-size:9.5pt;line-height:5.4mm;margin-top:0;white-space:nowrap}
.sb{display:inline-block;width:4.6mm;height:4.6mm;border:1.4px solid #000;vertical-align:middle;margin-right:1.5mm}
.box{width:6.5mm;height:6.5mm;border:1.5px solid #000;flex:none}.l{font-weight:bold;width:5mm;flex:none}
"""
two = 0; SETP = {}; SETE = {}
for k in range(1, 4):
    os.makedirs(f"{a.out}/set_{k}", exist_ok=True); key["sets"][str(k)] = {}
    all_brf, all_htm = [], []
    for g, members in enumerate(gids, 1):
        order = members[:]; random.Random(f"{a.seed}|order|{k}|{g}").shuffle(order)
        rot = [(0, 1, 2), (1, 2, 0), (2, 0, 1)]   # leftovers rotate over groups and sets, so no system favours a position
        if NS == 3: perms = list(itertools.permutations(range(3))) * (len(order) // 6) + [rot[(g + k + j) % 3] for j in range(len(order) % 6)]
        else: perms = [(0, 1), (1, 0)] * (len(order) // 2) + [((0, 1), (1, 0))[(g + k) % 2]] * (len(order) % 2)
        random.Random(f"{a.seed}|perm|{k}|{g}").shuffle(perms)
        rows = []
        for n, i in enumerate(order, 1):
            same = {}
            for s in FILES: same.setdefault(txt(s, i), []).append(s)
            cands = list(same.items())
            if len(cands) == NS: cands = [cands[j] for j in perms[n - 1]]   # positions balanced within the group
            else: random.Random(f"{a.seed}|cand|{k}|{i}").shuffle(cands)
            rows.append({"n": n, "id": i, "gold": gold(i), "reader_lora_distance": dist[i], "raw": {s: out_[cond_of[i]][s][i]["hyp"] for s in FILES},
                         "cond": cond_of[i], "damaged": inp[cond_of[i]][i]["braille"], "clean": inp[cond_of[i]][i]["braille_clean"],
                         "braille_lines": wrap(num(g) + "\u2824" + num(n) + " " + inp[cond_of[i]][i]["braille_clean"].strip(), a.cells),
                         "damaged_lines": wrap("\u283f\u283f " + inp[cond_of[i]][i]["braille"].strip(), a.cells),
                         "candidates": [{"letter": "ABC"[j], "systems": sy, "text": t} for j, (t, sy) in enumerate(cands)]})
        if k == 1: two += sum(len(r["candidates"]) == 2 for r in rows)
        for r in rows:   # print dot pictures use the full page width; the embossed lines keep --cells
            r["p_clean"] = wrap(r["clean"].strip(), a.print_cells); r["p_dmg"] = wrap("\u283f\u283f " + r["damaged"].strip(), a.print_cells)
        def mm(r):   # estimated print height of an item
            cl = sum(max(6.5, math.ceil(len(c["text"]) / 35) * 5.0) + 0.8 for c in r["candidates"])
            return 2.2 + len(r["p_clean"]) * LINE_MM + 0.8 + cl + 2.0 + len(r["p_dmg"]) * LINE_MM + 0.6 + 5.4
        # print pages: packed by height. Embossed pages: the passages flow on from page to page, as in a braille book.
        pages, cur, hh = [], [], 0.0
        for r in rows:
            h = mm(r)
            if cur and (hh + h > a.print_mm - (7 if not pages else 0) or len(cur) >= a.per_page): pages.append(cur); cur, hh = [], 0.0
            cur.append(r); hh += h
        pages.append(cur); SETP[k] = SETP.get(k, 0) + len(pages)
        for p, page in enumerate(pages, 1):
            for r in page: r["print_page"] = p
        el = []
        for r in rows: r["braille_page"] = len(el) // (a.lines - 1) + 1; el += r["braille_lines"] + r["damaged_lines"]
        epages = [el[j:j + a.lines - 1] for j in range(0, len(el), a.lines - 1)]; SETE[k] = SETE.get(k, 0) + len(epages)
        brf, uni, htm = [], [], []
        for p, body in enumerate(epages, 1):
            lines = [f"{num(k)}\u2824{num(g)}\u2824{num(p)}"] + body   # no blank lines: a passage starts at the margin, continuation lines are indented
            assert len(lines) <= a.lines and all(len(x) <= a.cells for x in lines)
            uni.append("\n".join(lines)); brf.append("\r\n".join(to_brf(x) for x in lines))
        for p, page in enumerate(pages, 1):
            it = ""
            for r in page:
                cs = "".join(f"<div class=c><div class=box></div><div class=l>{c['letter']}</div><div>{marked(c['text'], [o['text'] for o in r['candidates'] if o is not c])}</div></div>" for c in r["candidates"])
                it += f"<div class=item><div class=n>{g}-{r['n']}</div><div class=body><div class=br>{dots(r['p_clean'])}</div>{cs}<div class=dm><div class=br>{dots(r['p_dmg'])}</div><div class=q>这句有损坏的盲文，像您实际遇到过的有错误的盲文吗？　<span class=sb></span>像 Yes　<span class=sb></span>不像 No　<span class=sb></span>不确定 Not sure</div></div></div></div>"
            idline = "<div class=id>编号 / ID：__________　日期 / Date：__________　开始时间 / Start：________　结束时间 / End：________</div>" if p == 1 else ""
            htm.append(f"<div class=page><div class=hd><span>第 {k} 套 · 第 {g} 组 · 第 {p} 页（共 {len(pages)} 页）　Set {k} · Group {g} · Page {p} of {len(pages)}</span><span>{g}-{page[0]['n']} … {g}-{page[-1]['n']}</span></div>{idline}{it}</div>")
        base = f"{a.out}/set_{k}/group_{g:02d}"
        open(base + ".brf", "w", newline="").write("\r\n\f".join(brf) + "\r\n")
        open(base + "_braille.txt", "w").write("\n\f\n".join(uni) + "\n")
        open(base + ".html", "w").write(f"<!doctype html><meta charset=utf-8><title>Set {k} group {g}</title><style>{CSS}</style>{''.join(htm)}")
        all_brf += brf; all_htm += htm
        key["sets"][str(k)][str(g)] = [{kk: v for kk, v in r.items() if kk not in ("braille_lines", "damaged_lines", "p_clean", "p_dmg")} for r in rows]
    # the whole set in one file each, for printing everything in one job
    open(f"{a.out}/set_{k}/all_groups.brf", "w", newline="").write("\r\n\f".join(all_brf) + "\r\n")
    open(f"{a.out}/set_{k}/all_groups.html", "w").write(f"<!doctype html><meta charset=utf-8><title>Set {k}</title><style>{CSS}</style>{''.join(all_htm)}")
stats["two_candidate_items"] = two; stats["print_pages_per_set"] = SETP; stats["braille_pages_per_set"] = SETE
key["stats"] = stats
json.dump(key, open(f"{a.out}/key.json", "w"), ensure_ascii=False, indent=1)
DOC_CSS = """@page{size:A4;margin:12mm 15mm}body{font-family:'PingFang SC','Songti SC','Noto Sans CJK SC','Microsoft YaHei',sans-serif;font-size:9.9pt;line-height:1.33;color:#000}
h1{font-size:15pt;margin:0 0 1.5mm}h2{font-size:11.5pt;margin:2.4mm 0 0.8mm;border-bottom:1px solid #000}p,li{margin:0.8mm 0}ul,ol{margin:1mm 0;padding-left:6mm}svg{vertical-align:middle}.en{page-break-before:always}
table{border-collapse:collapse;margin:2mm 0}td,th{border:1px solid #000;padding:0.8mm 4mm;text-align:center}td.t{text-align:left}
code{font-family:Menlo,Consolas,monospace;font-size:9.5pt}"""
EX = """<table><tr><th>{h1}</th><th>A</th><th>B</th><th>C</th></tr>
<tr><td class=t>{r1}</td><td>1</td><td>2</td><td>3</td></tr><tr><td class=t>{r2}</td><td>1</td><td>1</td><td>3</td></tr>
<tr><td class=t>{r3}</td><td>1</td><td>2</td><td>2</td></tr><tr><td class=t>{r4}</td><td>1</td><td>1</td><td>1</td></tr></table>"""
GS = a.group_size; HEX = dots([num(1) + chr(0x2824) + num(2) + chr(0x2824) + num(3)])
INSTR = f"""<!doctype html><meta charset=utf-8><title>Instructions</title><style>{DOC_CSS}body{{font-size:9.6pt;line-height:1.32}}</style>
<h1>盲文阅读评估：说明</h1>
<p>感谢您参加。任务时间为一小时，中途可以休息。请独立完成，不要与其他人讨论，也不要查阅资料。</p>
<h2>您拿到的材料</h2>
<ul><li>题目分成若干<b>组</b>，每组 {GS} 题。每一组有一本<b>盲文册</b>（凸点纸）和一本<b>文字册</b>（普通打印纸），两册按<b>题号</b>对应（页码不同）。</li>
<li>盲文册每页第一行是“套号-组号-页码”，例如 {HEX} 表示第 1 套第 2 组第 3 页；每道题以“组号-题号”开头，例如 2-7 是第 2 组第 7 题；文字册上每题左侧印有同样的题号。</li>
<li>文字册每题的点字图与盲文册内容相同（换行位置不同）。您可以摸读盲文册，也可以看点字图。</li></ul>
<h2>做题顺序</h2>
<ul><li>请<b>从第 1 组开始，按组号顺序</b>做，做完一组再做下一组。</li>
<li>一小时内能做几组就做几组，<b>不需要全部做完</b>。时间到时如果一组没有做完，停在当前题目即可。</li>
<li>每开始一组，请在该组文字册第 1 页填写编号、日期和开始时间，做完后填写结束时间。</li></ul>
<h2>每一题怎么做</h2>
<ol><li>阅读这一题的<b>第一段</b>盲文，这是正确的原句（带声调）。</li>
<li>阅读文字册上这一题的三段汉字 A、B、C。它们是三种不同方法阅读这句话的有损坏版本后写出的汉字。</li>
<li>判断哪一段汉字<b>最准确地表达了这句盲文的内容</b>，在每段前面的方框里用笔写上名次：<b>1 表示最好</b>，2 其次，3 最差。</li>
<li>每题下方还有<b>同一句话的“有损坏”版本</b>（盲文册中以两个满点符 {dots([chr(0x283f) * 2])} 开头）：其中一些方有错点、漏点、多点，或多出、缺少了方。请读一读，并回答：它<b>像不像您实际遇到过的有错误的盲文</b>（例如点磨损、抄写或刻印错误、机器识别错误）？在“像 / 不像 / 不确定”中勾选一个。</li></ol>
<h2>可以并列</h2>
<p>如果两段或三段一样好（或一样差），请写相同的数字。只有在您确实分不出好坏时才并列。例如：</p>
{EX.format(h1="情况", r1="三段各不相同，A 最好，C 最差", r2="A 和 B 一样好，C 较差", r3="A 最好，B 和 C 一样差", r4="三段一样好")}
<h2>判断标准</h2>
<ul><li>以盲文为准：看汉字是否忠实于盲文所写的字词，而不是哪一段读起来更通顺。</li>
<li>错字越少越好。改变意思的错误（人名、地名、数字、词语写错）比标点或格式上的差别更严重。</li>
<li>加粗并带下划线的字是几段汉字之间<b>不同</b>的地方，方便您比较；它们不一定是错的，请对照盲文判断。</li>
<li>有些题目只有两段汉字（两种方法写出了相同的文字），只需填两个方框。每个方框都要填。如果某一题盲文读不清楚，请尽力判断，并在题号旁边写一个“?”。</li></ul>
<div class=en><h1>Braille reading evaluation: instructions</h1>
<p>Thank you for taking part. The session lasts one hour and you may take breaks. Please work on your own, without discussing the items with others or looking anything up.</p>
<h2>What you have</h2>
<ul><li>The items come in <b>groups</b> of {GS}. Each group has a <b>braille booklet</b> (embossed) and a <b>print booklet</b> (ordinary paper); the two are matched by <b>item number</b> (their page numbers differ).</li>
<li>The first line of every braille page is "set-group-page", for example {HEX} means set 1, group 2, page 3; every item begins with "group-item", for example 2-7 is item 7 of group 2; the print booklet shows the same number to the left of each item.</li>
<li>The dot picture above the texts of each item in the print booklet shows the same braille as the embossed booklet (with different line breaks). You may read the embossed booklet by touch or read the dot picture.</li></ul>
<h2>Order of work</h2>
<ul><li><b>Start with group 1 and work through the groups in number order</b>, finishing one group before starting the next.</li>
<li>Do as many groups as you can in the hour. <b>You do not need to finish them all.</b> If time runs out in the middle of a group, stop at the item you are on.</li>
<li>When you start a group, fill in your ID, the date and the start time on page 1 of its print booklet, and the end time when you finish it.</li></ul>
<h2>For each item</h2>
<ol><li>Read the <b>first</b> braille passage of the item: this is the correct sentence (with tone marks).</li>
<li>Read the three Chinese texts A, B and C for that item in the print booklet. They were written by three different methods after reading the damaged version of this sentence.</li>
<li>Decide which text <b>most accurately says what the braille says</b>, and write a rank in the box in front of each text with a pen: <b>1 is the best</b>, then 2, and 3 is the worst.</li>
<li>Below each item is a <b>damaged version of the same sentence</b> (in the braille booklet it starts with two full cells {dots([chr(0x283f) * 2])}): some cells have wrong, missing or extra dots, and some cells are added or missing. Read it and answer: does it <b>look like faulty braille you meet in practice</b> (for example worn dots, copying or embossing mistakes, machine reading errors)? Tick one of Yes / No / Not sure.</li></ol>
<h2>Ties are allowed</h2>
<p>If two or all three texts are equally good (or equally bad), give them the same number. Use a tie only when you really cannot say which is better. Examples:</p>
{EX.format(h1="Situation", r1="All different: A best, C worst", r2="A and B equally good, C worse", r3="A best, B and C equally bad", r4="All three equally good")}
<h2>How to judge</h2>
<ul><li>Judge against the braille: is the text faithful to the words written in braille? Do not judge which text simply reads more smoothly.</li>
<li>Fewer wrong characters is better. Errors that change the meaning (a wrong name, place, number or word) are more serious than differences in punctuation or formatting.</li>
<li>Bold underlined characters mark where the texts <b>differ from each other</b>, to make comparing easier. They are not necessarily wrong; check them against the braille.</li>
<li>Some items have only two texts (two methods wrote the same text); fill in two boxes. Fill in every box. If the braille of an item is hard to read, do your best and write a "?" next to the item number.</li></ul></div>"""
if NS == 2:
    EX2 = "<table><tr><th>{h}</th><th>A</th><th>B</th></tr><tr><td class=t>{r1}</td><td>1</td><td>2</td></tr><tr><td class=t>{r2}</td><td>2</td><td>1</td></tr><tr><td class=t>{r3}</td><td>1</td><td>1</td></tr></table>"
    for o, n in [
        ("三段汉字 A、B、C。它们是三种不同方法", "两段汉字 A 和 B。它们是两种不同方法"),
        ("哪一段汉字<b>最准确地表达了这句盲文的内容</b>，在每段前面的方框里用笔写上名次：<b>1 表示最好</b>，2 其次，3 最差。", "哪一段汉字<b>更准确地表达了这句盲文的内容</b>，在每段前面的方框里用笔写上名次：<b>1 表示较好</b>，2 表示较差。"),
        ("如果两段或三段一样好（或一样差），请写相同的数字。只有在您确实分不出好坏时才并列。例如：", "如果两段一样好（或一样差），两个方框都写 1。只有在您确实分不出好坏时才并列。例如："),
        (EX.format(h1="情况", r1="三段各不相同，A 最好，C 最差", r2="A 和 B 一样好，C 较差", r3="A 最好，B 和 C 一样差", r4="三段一样好"), EX2.format(h="情况", r1="A 较好", r2="B 较好", r3="两段一样好")),
        ("加粗并带下划线的字是几段汉字之间", "加粗并带下划线的字是两段汉字之间"),
        ("<li>有些题目只有两段汉字（两种方法写出了相同的文字），只需填两个方框。每个方框都要填。", "<li>每个方框都要填。"),
        ("Read the three Chinese texts A, B and C for that item in the print booklet. They were written by three different methods", "Read the two Chinese texts A and B for that item in the print booklet. They were written by two different methods"),
        ("Decide which text <b>most accurately says what the braille says</b>, and write a rank in the box in front of each text with a pen: <b>1 is the best</b>, then 2, and 3 is the worst.", "Decide which text <b>more accurately says what the braille says</b>, and write a rank in the box in front of each text with a pen: <b>1 is the better one</b>, 2 the worse one."),
        ("If two or all three texts are equally good (or equally bad), give them the same number. Use a tie", "If the two texts are equally good (or equally bad), write 1 in both boxes. Use a tie"),
        (EX.format(h1="Situation", r1="All different: A best, C worst", r2="A and B equally good, C worse", r3="A best, B and C equally bad", r4="All three equally good"), EX2.format(h="Situation", r1="A better", r2="B better", r3="Equally good")),
        ("<li>Some items have only two texts (two methods wrote the same text); fill in two boxes. Fill in every box.", "<li>Fill in every box."),
    ]:
        assert INSTR.count(o) == 1, o[:40]; INSTR = INSTR.replace(o, n)
open(f"{a.out}/instructions.html", "w").write(INSTR)
COORD = f"""<!doctype html><meta charset=utf-8><title>Coordinator guide</title><style>{DOC_CSS}body{{font-size:9.3pt;line-height:1.3}}</style>
<h1>协调人指南：打印与装订</h1>
<h2>文件</h2>
<p>共 3 套（每位标注者一套），每套 {NG} 组，每组 {GS} 题。文件在 <code>set_1</code>、<code>set_2</code>、<code>set_3</code> 三个文件夹里，每组有：</p>
<table><tr><th>文件（以第 1 组为例）</th><th>用途</th></tr>
<tr><td class=t><code>group_01.brf</code></td><td class=t>盲文刻印文件</td></tr>
<tr><td class=t><code>group_01.pdf</code></td><td class=t>文字册，A4 单面打印</td></tr>
<tr><td class=t><code>group_01_braille.txt</code></td><td class=t>备用：相同内容的 Unicode 盲文</td></tr></table>
<p>每个文件夹里还有<b>整套合并文件</b>，一次即可印完一套：<code>all_groups.brf</code>（盲文刻印）、<code>all_groups.pdf</code>（文字册）。文字册每题都印有点字图，无法刻印时可以直接用文字册代替盲文册。另有 <code>instructions.pdf</code>（给标注者的说明，中文、英文各一页，每人一份），以及问卷 <code>survey.pdf</code>（一页）和它的盲文版 <code>survey.brf</code>：每人一份，<b>在全部标注结束后</b>填写，答案写在 <code>survey.pdf</code> 上（可由协调人代笔）。</p>
<p><b>三套的题目相同</b>，同一组号在三套里是同样的 {GS} 道题，只是题目顺序和 A/B/C 的顺序不同。每位标注者只使用自己那一套，盲文册和文字册必须是<b>同一套、同一组</b>。</p>
<h2>印多少</h2>
<ul><li>三位标注者都<b>从第 1 组开始、按组号顺序</b>做，这样每一道做过的题都有三个人的判断。</li>
<li>请把三套的 {NG} 组<b>全部</b>刻印和打印：三套的盲文分别为 {' / '.join(str(SETE[k]) for k in (1, 2, 3))} 页（合计 {sum(SETE.values())} 页），文字册分别为 {' / '.join(str(SETP[k]) for k in (1, 2, 3))} 页（合计 {sum(SETP.values())} 页）。标注者不一定都做完，没用到的不必寄回。</li></ul>
<h2>刻印盲文</h2>
<ul><li><code>.brf</code> 文件已经是盲文（Braille ASCII，北美六点对照表），请<b>逐方刻印，不要再经过汉盲翻译软件</b>，否则声调和分词会被改变。</li>
<li>版面：每行最多 {a.cells} 方，每页最多 {a.lines} 行；文件中用换页符分页，每页第一行的“套号-组号-页码”标明它属于哪一组；段落之间不空行，每段盲文顶格开始，续行缩进两方，一段可以接排到下一页。单面刻印。如需其他格式或每行方数不同，请告诉我们。</li>
<li>请先刻印第 1 套第 1 组第 1 页，与 <code>set_1/group_01_braille.txt</code> 第 1 页逐行比对，确认一致后再刻印其余部分。</li></ul>
<h2>如何把盲文页和文字页对应起来</h2>
<ol><li>盲文每页第一行是“套号-组号-页码”（如 {HEX} = 第 1 套第 2 组第 3 页），盲文册中每道题以“组号-题号”开头（如 2-7），文字册上每题左侧印有同样的题号，页眉右侧印有该页的题号范围。<b>两册按题号对应，页码不需要一致</b>（盲文册页数较多）。</li>
<li>每刻印出一页，请用铅笔在该页右下角写上“套号-组号-页码”（如 1-2-3），方便明眼人整理。</li>
<li><b>每一组装订成两本</b>：盲文册按页码排好，左上角装订；文字册同样排好，左上角装订。标注时两本并排摆放，按题号对照。</li>
<li>每位标注者一个文件袋，写上“第 N 套”，里面按组号放好各组的两本册子和一份说明。</li></ol>
<h2>标注当天</h2>
<ul><li>先请标注者阅读说明（或读给他们听），再开始。每人一套，独立完成，共一小时。</li>
<li>名次用笔直接写在文字册的方框里。每组第 1 页填写编号（不必写真实姓名）、日期、开始和结束时间。</li>
<li>结束后请把做过的文字册扫描或拍照发回，也可以把名次录入 <code>answers_entry.csv</code>。盲文册不必寄回。</li></ul>
<div class=en><h1>Coordinator guide: printing and assembly</h1>
<h2>Files</h2>
<p>There are 3 sets (one per annotator), each with {NG} groups of {GS} items. The files are in the folders <code>set_1</code>, <code>set_2</code> and <code>set_3</code>; each group has:</p>
<table><tr><th>File (group 1 as the example)</th><th>What it is</th></tr>
<tr><td class=t><code>group_01.brf</code></td><td class=t>Embosser file</td></tr>
<tr><td class=t><code>group_01.pdf</code></td><td class=t>Print booklet, A4 single-sided</td></tr>
<tr><td class=t><code>group_01_braille.txt</code></td><td class=t>Fallback: the same pages as Unicode braille</td></tr></table>
<p>Each folder also has <b>the whole set in one file</b>, to produce a set in one job: <code>all_groups.brf</code> (embosser), and <code>all_groups.pdf</code> (print booklets). Every item in the print booklets also shows its braille as dots, so the print booklets can stand in for the embossed ones if embossing is not possible. There is also <code>instructions.pdf</code> (for annotators, one page Chinese and one page English; one copy each), and a survey, <code>survey.pdf</code> (one page) with its braille version <code>survey.brf</code>: one copy each, filled in <b>after all the annotation is finished</b>, with the answers written on <code>survey.pdf</code> (the coordinator may write them down).</p>
<p><b>The three sets contain the same items</b>: a group number holds the same {GS} sentences in every set, with a different item order and A/B/C order. Each annotator uses only their own set, and a braille booklet and print booklet must come from the <b>same set and the same group</b>.</p>
<h2>How much to produce</h2>
<ul><li>All three annotators <b>start with group 1 and work in number order</b>, so that every item that gets judged is judged by all three.</li>
<li>Please emboss and print <b>all</b> {NG} groups of all three sets: braille: {' / '.join(str(SETE[k]) for k in (1, 2, 3))} pages for sets 1 / 2 / 3 ({sum(SETE.values())} in total); print: {' / '.join(str(SETP[k]) for k in (1, 2, 3))} pages ({sum(SETP.values())} in total). Annotators may not get through all of them; unused booklets need not be returned.</li></ul>
<h2>Embossing</h2>
<ul><li>The <code>.brf</code> files are already braille (Braille ASCII, North American six-dot table). Emboss them <b>cell for cell, without running them through Chinese braille translation software</b>, which would change the tone marks and word spacing.</li>
<li>Layout: at most {a.cells} cells per line and {a.lines} lines per page; pages are separated by form feeds, and the first line of each page (set-group-page) says which group it belongs to; there are no blank lines, every passage starts at the margin, continuation lines are indented two cells, and a passage may run on to the next page. Emboss single-sided. Tell us if another format or line width is needed.</li>
<li>Emboss set 1, group 1, page 1 first and compare it line by line with page 1 of <code>set_1/group_01_braille.txt</code> before embossing the rest.</li></ul>
<h2>Keeping braille pages and print pages together</h2>
<ol><li>The first line of every braille page is "set-group-page" (for example {HEX} = set 1, group 2, page 3). In the braille booklet every item begins with "group-item" (for example 2-7); the print booklet shows the same number to the left of each item, and the range of items on a page at the right of its header. <b>The two booklets are matched by item number; their page numbers differ</b> (the braille booklet has more pages).</li>
<li>As each embossed page comes out, pencil "set-group-page" (for example 1-2-3) in its bottom right corner so that sighted helpers can sort the pages.</li>
<li><b>Bind each group as two booklets</b>: the braille pages in order, stapled at the top left, and the print pages in the same order, stapled at the top left. The annotator lays them side by side and matches items by number.</li>
<li>One folder per annotator, labelled "Set N", holding the two booklets of each group in group order and one copy of the instructions.</li></ol>
<h2>On the day</h2>
<ul><li>Have each annotator read the instructions (or read them aloud) before starting. One set per person, working alone, one hour in total.</li>
<li>Ranks are written with a pen in the boxes of the print booklet. On page 1 of each group the annotator fills in an ID (no real name needed), the date, and the start and end times.</li>
<li>Afterwards, scan or photograph the print booklets that were used and send them back, or type the ranks into <code>answers_entry.csv</code>. The braille booklets do not need to be returned.</li></ul></div>"""
if NS == 2: COORD = COORD.replace("A/B/C", "A/B")
open(f"{a.out}/coordinator.html", "w").write(COORD)
with open(f"{a.out}/answers_entry.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["set", "annotator_id", "group", "item", "rank_A", "rank_B"] + (["rank_C"] if NS == 3 else []) + ["realistic (yes/no/unsure)"])
    for k in "123":
        for g, rows in key["sets"][k].items():
            for r in rows: w.writerow([k, "", g, r["n"], "", ""] + (["" if len(r["candidates"]) == 3 else "-"] if NS == 3 else []) + [""])
print(json.dumps(stats, ensure_ascii=False))
