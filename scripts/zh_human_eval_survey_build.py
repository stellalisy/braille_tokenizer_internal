"""Build the annotator survey for the Chinese human evaluation: a one-page bilingual print sheet
(survey.html). The annotators are sighted teachers at a school for the blind, so the questions ask
about the braille their students write and there is no embossed version.

Usage (repo root, CPU only, no dependencies):
  python3 scripts/zh_human_eval_survey_build.py --out exp/human_eval/zh_damage
"""
import argparse
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
ONE, MANY = ("只选一项", "tick one"), ("可多选", "tick all that apply")
S = [  # (section zh, en, [(question zh, en, how, [(option zh, en)])])
 ("关于您", "About you", [
  ("您教视障学生多少年了？", "How long have you taught blind students?", ONE,
   [("不到五年", "under 5 years"), ("五到十五年", "5 to 15 years"), ("十五年以上", "over 15 years")]),
  ("您通常怎样读盲文？", "How do you usually read braille?", ONE,
   [("用眼看", "by sight"), ("用手摸", "by touch"), ("两者都用", "both")]),
  ("您和学生平时主要使用哪一种盲文？", "Which braille do you and your students mainly use?", ONE,
   [("现行盲文", "Current Chinese Braille"), ("国家通用盲文", "National Common Braille"), ("两种都用", "both")])]),
 ("学生写的盲文", "Braille written by students", [
  ("您多久阅读一次学生写的盲文（作业、试卷、笔记）？", "How often do you read braille written by students (homework, exams, notes)?", ONE,
   [("每天", "daily"), ("每周几次", "a few times a week"), ("每周一次或更少", "weekly or less"), ("很少", "rarely")]),
  ("学生写的盲文中，您多久会遇到错误？", "How often does students' braille contain errors?", ONE,
   [("几乎每份都有", "in almost every piece"), ("经常", "often"), ("有时", "sometimes"), ("很少", "rarely")]),
  ("哪些错误最常见？", "Which errors are most common?", MANY,
   [("少点", "a missing dot"), ("多点", "an extra dot"), ("点位写错", "a dot in the wrong position"), ("写反（左右镜像）", "a mirrored cell"),
    ("漏写一方", "a missing cell"), ("多写一方", "an extra cell"), ("其他", "other")]),
  ("学生写盲文时，标声调的情况是？", "How do students mark tones when they write?", ONE,
   [("大多标", "mostly marked"), ("只在容易混淆时标", "only where confusion is likely"), ("很少标", "rarely marked")]),
  ("除了学生的书写错误，您还遇到过哪些有问题的盲文？", "Apart from students' writing errors, which other faulty braille have you met?", MANY,
   [("点磨损或被压平", "worn or flattened dots"), ("刻印或印刷故障", "embossing or printing faults"), ("软件转换的盲文有错", "errors in software-converted braille"),
    ("扫描或拍照识别的盲文有错", "errors in scanned or photographed braille"), ("没有遇到过", "none")])]),
 ("把盲文转成汉字", "Turning braille into print", [
  ("您多久需要把盲文转写成汉字（例如把学生的作业、试卷或其他材料转给不懂盲文的人）？", "How often do you need to turn braille into print (for example students' homework, exams or other material, for people who do not read braille)?", ONE,
   [("每周", "weekly"), ("每月", "monthly"), ("每学期几次", "a few times a term"), ("很少或从不", "rarely or never")]),
  ("现在通常怎样做？", "How is it usually done now?", MANY,
   [("自己或同事手工转写", "transcribed by hand by me or a colleague"), ("使用软件", "with software"), ("读出来由别人记录", "read aloud while someone writes it down"), ("一般不转", "it is usually not done")]),
  ("您用过把盲文转成汉字的软件或扫描识别工具吗？遇到有错误的盲文时效果如何？", "Have you used software or scanning tools that turn braille into print? How did they do on braille with errors?", ONE,
   [("没用过", "never used one"), ("效果好", "worked well"), ("错误较多", "many errors"), ("基本不能用", "unusable")]),
  ("把盲文自动转成汉字时，哪一种错误的结果更糟？", "When braille is turned into print automatically, which wrong result is worse?", ONE,
   [("明显读不通的文字", "text that is visibly garbled"), ("读起来通顺、但意思和原文不同的文字", "fluent text that says something different from the braille"), ("一样糟", "equally bad")]),
  ("其他意见：", "Other comments:", None, [])])]
TITLE = ("盲文阅读评估：问卷", "Braille reading evaluation: survey")
INTRO = ("请在完成全部题目之后填写。没有对错之分，可以跳过不想回答的问题。", "Please fill this in after finishing the items. There are no right or wrong answers, and you may skip any question.")
h = [f"""<!doctype html><meta charset=utf-8><title>Survey</title><style>@page{{size:A4;margin:11mm 14mm}}
body{{font-family:'PingFang SC','Songti SC','Noto Sans CJK SC','Microsoft YaHei',sans-serif;font-size:9.3pt;line-height:1.25;color:#000;margin:0}}
h1{{font-size:14pt;margin:0 0 1mm}}h2{{font-size:11pt;margin:2.2mm 0 0.6mm;border-bottom:1px solid #000;padding-bottom:0.5mm}}h2 span,.e{{font-weight:normal;color:#333;font-size:8.6pt}}
.q{{margin:1.4mm 0 0.3mm;font-weight:bold}}.o{{margin:0 0 0 5mm}}.o span.i{{display:inline-block;margin:0.4mm 5mm 0.4mm 0;white-space:nowrap}}.o.l span.i{{display:block;white-space:normal}}
.b{{display:inline-block;width:3.6mm;height:3.6mm;border:1.2px solid #000;vertical-align:-0.6mm;margin-right:1.2mm}}.ln{{border-bottom:1px solid #000;height:6.5mm;margin-left:5mm}}
.id{{margin:1mm 0}}</style><h1>{TITLE[0]}　<span class=e>{TITLE[1]}</span></h1>
<div>{INTRO[0]}<br><span class=e>{INTRO[1]}</span></div><div class=id>编号 / ID：__________　　第 ____ 套 / Set ____</div>"""]
n = 0
for zs, es, qs in S:
    h.append(f"<h2>{zs}　<span>{es}</span></h2>")
    for zq, eq, how, opts in qs:
        n += 1
        h.append(f"<div class=q>{n}. {zq}{'（' + how[0] + '）' if how else ''}　<span class=e>{eq}{' (' + how[1] + ')' if how else ''}</span></div>")
        if opts:
            cls = " l" if max(len(o[1]) for o in opts) > 30 else ""
            h.append(f"<div class='o{cls}'>" + "".join(f"<span class=i><span class=b></span>{zo}　<span class=e>{eo}</span></span>" for zo, eo in opts) + "</div>")
        else: h.append("<div class=ln></div>" * 2)
open(f"{a.out}/survey.html", "w").write("".join(h))
print("questions", n)
