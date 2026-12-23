"""Build the annotator survey for the Chinese human evaluation: a one-page bilingual print sheet
(survey.html) and an embossed Chinese version (survey.brf, survey_braille.txt; liblouis zhcn-g1
forward translation, so the braille is machine-made and should be read by a braille reader before use).

Usage (repo root, CPU only, after `source scripts/env.sh`):
  python scripts/zh_human_eval_survey_build.py --out exp/human_eval/zh_damage
"""
import argparse, louis
SEG = {x.replace("|", ""): x.replace("|", " ") for x in """盲文|阅读|评估：问卷
请|在|完成|全部|题目|之后|填写。没有|对错|之分，可以|跳过|不想|回答|的|问题。
只|选|一项
可|多选
最多|选|两项
关于|您
您|阅读|盲文|多少|年|了？
不到|五年
五|到|十五|年
十五|年|以上
您|平时|主要|阅读|哪|一种|盲文？
现行|盲文
国家|通用|盲文
两种|都|读
您|多久|阅读|一次|盲文？
每天
每周
更|少
您|自己|写|盲文|时，怎样|标|声调？
都|标
只|在|容易|混淆|时|标
很少|标
您|读到|的|别人|写|的|盲文，标|声调|的|情况|是？
大多|标|了
有时|标
有|错误|的|盲文
您|多久|会|遇到|有|错误|或|损坏|的|盲文？
经常
有时
很少
从未
这些|错误|通常|来自|哪里？
点|磨损|或|被|压平
手写|错误
刻印|或|印刷|故障
机器|转换|的|盲文
扫描|或|拍照|的|盲文
其他
盲文|有|错误|时，您|通常|还|能|读懂|意思|吗？
几乎|总|能
通常|能
有时|能
很少|能
设想|有|一个|电脑|程序，能|把|盲文（包括|有|错误|或|损坏|的|盲文）自动|转成|汉字。
您|觉得|它|在|哪些|方面|会|有用？
把|盲文|笔记|或|作业|转成|汉字，给|明眼|的|老师、家人|或|同事|看
把|旧|的|盲文|书籍|和|资料|数字化
检查|自己|写|的|盲文|有|没有|错
让|人工|智能|助手|读懂|我|写|的|或|拍下|的|盲文
帮助|学|盲文|的|人|检查|自己|读|得|对|不|对
对|我|用处|不|大
上|一题|中，哪|一项|对|您|最|重要？请|写出|它|的|编号。
转出|的|汉字|中，哪|种|错误|最|严重？
人名、地名|写错
数字|写错
词语|写错，意思|变|了
同音字|写错
标点|错误
盲文|不|清楚|时，您|希望|程序|怎样|做？
给出|它|认为|最|可能|的|文字
把|不|确定|的|地方|标|出来
两者|都|要
其他|意见|或|顾虑：""".split("\n")}   # word division for the braille (hand-segmented)
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True)
ap.add_argument("--cells", type=int, default=30); ap.add_argument("--lines", type=int, default=25)
a = ap.parse_args()
ONE, MANY = ("只选一项", "tick one"), ("可多选", "tick all that apply")
S = [  # (section zh, en, [(question zh, en, how, [(option zh, en)])])
 ("关于您", "About you", [
  ("您阅读盲文多少年了？", "How long have you been reading braille?", ONE,
   [("不到五年", "under 5 years"), ("五到十五年", "5 to 15 years"), ("十五年以上", "over 15 years")]),
  ("您平时主要阅读哪一种盲文？", "Which braille do you mainly read?", ONE,
   [("现行盲文", "Current Chinese Braille"), ("国家通用盲文", "National Common Braille"), ("两种都读", "both")]),
  ("您多久阅读一次盲文？", "How often do you read braille?", ONE,
   [("每天", "daily"), ("每周", "weekly"), ("更少", "less often")]),
  ("您自己写盲文时，怎样标声调？", "When you write braille, how do you mark tones?", ONE,
   [("都标", "always"), ("只在容易混淆时标", "only where confusion is likely"), ("很少标", "rarely")]),
  ("您读到的别人写的盲文，标声调的情况是？", "In braille written by others, how often are tones marked?", ONE,
   [("大多标了", "mostly"), ("有时标", "sometimes"), ("很少标", "rarely")])]),
 ("有错误的盲文", "Braille with errors", [
  ("您多久会遇到有错误或损坏的盲文？", "How often do you meet braille with errors or damage?", ONE,
   [("经常", "often"), ("有时", "sometimes"), ("很少", "rarely"), ("从未", "never")]),
  ("这些错误通常来自哪里？", "Where do the errors usually come from?", MANY,
   [("点磨损或被压平", "worn or flattened dots"), ("手写错误", "hand-writing mistakes"), ("刻印或印刷故障", "embossing or printing faults"),
    ("机器转换的盲文", "machine-converted braille"), ("扫描或拍照的盲文", "scanned or photographed braille"), ("其他", "other")]),
  ("盲文有错误时，您通常还能读懂意思吗？", "When braille has errors, can you usually still work out the meaning?", ONE,
   [("几乎总能", "almost always"), ("通常能", "usually"), ("有时能", "sometimes"), ("很少能", "rarely")])]),
 ("设想有一个电脑程序，能把盲文（包括有错误或损坏的盲文）自动转成汉字。", "Imagine a computer program that turns braille, including braille with errors or damage, into Chinese text.", [
  ("您觉得它在哪些方面会有用？", "Where would it be useful?", MANY,
   [("把盲文笔记或作业转成汉字，给明眼的老师、家人或同事看", "turning braille notes or homework into print for sighted teachers, family or colleagues"),
    ("把旧的盲文书籍和资料数字化", "digitising old braille books and materials"),
    ("检查自己写的盲文有没有错", "checking my own braille writing for mistakes"),
    ("让人工智能助手读懂我写的或拍下的盲文", "letting an AI assistant read braille I wrote or photographed"),
    ("帮助学盲文的人检查自己读得对不对", "helping braille learners check their reading"),
    ("对我用处不大", "not much use to me"), ("其他", "other")]),
  ("上一题中，哪一项对您最重要？请写出它的编号。", "Which one of these matters most to you? Give its number.", None, []),
  ("转出的汉字中，哪种错误最严重？", "Which errors in the output are worst?", ("最多选两项", "tick up to two"),
   [("人名、地名写错", "wrong names or places"), ("数字写错", "wrong numbers"), ("词语写错，意思变了", "a wrong word that changes the meaning"),
    ("同音字写错", "a wrong character with the same sound"), ("标点错误", "punctuation")]),
  ("盲文不清楚时，您希望程序怎样做？", "When the braille is unclear, what should the program do?", ONE,
   [("给出它认为最可能的文字", "give its best guess"), ("把不确定的地方标出来", "mark the uncertain part"), ("两者都要", "both")]),
  ("其他意见或顾虑：", "Other comments or concerns:", None, [])])]
TITLE = ("盲文阅读评估：问卷", "Braille reading evaluation: survey")
INTRO = ("请在完成全部题目之后填写。没有对错之分，可以跳过不想回答的问题。", "Please fill this in after finishing the items. There are no right or wrong answers, and you may skip any question.")
# ---- print sheet
h = [f"""<!doctype html><meta charset=utf-8><title>Survey</title><style>@page{{size:A4;margin:11mm 14mm}}
body{{font-family:'PingFang SC','Songti SC','Noto Sans CJK SC','Microsoft YaHei',sans-serif;font-size:9.3pt;line-height:1.27;color:#000;margin:0}}
h1{{font-size:14pt;margin:0 0 1mm}}h2{{font-size:10.5pt;margin:2.2mm 0 0.6mm;border-bottom:1px solid #000;padding-bottom:0.5mm}}h2 span,.e{{font-weight:normal;color:#333;font-size:8.6pt}}
.q{{margin:1.3mm 0 0.3mm;font-weight:bold}}.o{{margin:0 0 0 5mm}}.o span.i{{display:inline-block;margin:0.3mm 4mm 0.3mm 0;white-space:nowrap}}.o.l span.i{{display:block;white-space:normal}}.o.c2{{columns:2}}.o.c2 span.i{{display:block;margin-right:0}}
.b{{display:inline-block;width:3.6mm;height:3.6mm;border:1.2px solid #000;vertical-align:-0.6mm;margin-right:1.2mm}}.ln{{border-bottom:1px solid #000;height:6.5mm;margin-left:5mm}}
.id{{margin:1mm 0}}</style><h1>{TITLE[0]}　<span class=e>{TITLE[1]}</span></h1>
<div>{INTRO[0]}<br><span class=e>{INTRO[1]}</span></div><div class=id>编号 / ID：__________　　第 ____ 套 / Set ____</div>"""]
n = 0
for zs, es, qs in S:
    h.append(f"<h2>{zs}　<span>{es}</span></h2>")
    for zq, eq, how, opts in qs:
        n += 1
        h.append(f"<div class=q>{n}. {zq}{'（' + how[0] + '）' if how else ''}　<span class=e>{eq}{' (' + how[1] + ')' if how else ''}</span>{'　________' if '编号' in zq else ''}</div>")
        if opts:
            m = max(len(o[1]) for o in opts); cls = " l" if m > 40 else " c2" if len(opts) >= 5 else ""
            h.append(f"<div class='o{cls}'>" + "".join(f"<span class=i><span class=b></span>{j}. {zo}　<span class=e>{eo}</span></span>" for j, (zo, eo) in enumerate(opts, 1)) + "</div>")
        elif "编号" not in zq: h.append("<div class=ln></div>" * 2)
open(f"{a.out}/survey.html", "w").write("".join(h))
# ---- embossed Chinese version
BRF = " A1B'K2L@CIF/MSP\"E3H9O6R^DJG>NTQ,*5<-U8V.%[$+X!&;:4\\0Z7(_?W]#Y)="
to_brf = lambda s: "".join(BRF[ord(c) - 0x2800] if 0x2800 <= ord(c) < 0x2840 else " " for c in s)
num = lambda k: "\u283c" + "".join("\u281a\u2801\u2803\u2809\u2819\u2811\u280b\u281b\u2813\u280a"[int(d)] for d in str(k))
br = lambda t: " ".join(louis.translateString(["unicode.dis", "zhcn-g1.ctb"], t).replace("\u2800", " ").split())
seg = lambda t: SEG[t]
def wrap(text, first="", rest="  "):
    out, cur = [], first
    for w in text.split():
        while len(w) > a.cells - len(rest):
            room = a.cells - len(cur) - (1 if cur.strip() else 0)
            if room > 3: out.append(cur + (" " if cur.strip() else "") + w[:room]); w = w[room:]
            else: out.append(cur)
            cur = rest
        add = (" " if cur.strip() else "") + w
        if len(cur) + len(add) > a.cells: out.append(cur); cur = rest + w
        else: cur += add
    if cur.strip(): out.append(cur)
    return out
L = wrap(br(seg(TITLE[0]))) + wrap(br(seg(INTRO[0]))); n = 0
for zs, es, qs in S:
    L += wrap(br(seg(zs)))
    for zq, eq, how, opts in qs:
        n += 1
        L += wrap(num(n) + " " + br(seg(zq) + ("（" + seg(how[0]) + "）" if how else "")))
        for j, (zo, eo) in enumerate(opts, 1): L += wrap(num(j) + " " + br(seg(zo)), first="  ", rest="    ")
assert all(len(x) <= a.cells for x in L)
pages = [L[j:j + a.lines] for j in range(0, len(L), a.lines)]
open(f"{a.out}/survey_braille.txt", "w").write("\n\f\n".join("\n".join(p) for p in pages) + "\n")
open(f"{a.out}/survey.brf", "w", newline="").write("\r\n\f".join("\r\n".join(to_brf(x) for x in p) for p in pages) + "\r\n")
print("questions", n, "embossed lines", len(L), "pages", len(pages), "liblouis", louis.version())
