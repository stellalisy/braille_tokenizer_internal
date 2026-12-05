"""Human-produced braille paired with print: NLS Braille Book Review (loc.gov/nls/bbr).

Each issue is published by the National Library Service for the Blind and Print Disabled as BRF
(electronic braille, UEB Grade 2, two parts) and as an HTML print edition. The braille is NLS's own
production, not output of our liblouis 3.32.0, so it tests reading braille liblouis did not generate.

Parsing:
  BRF  form feeds and page-number tokens (a final token after 3+ spaces) are removed; table-of-contents
       lines (guide dots) are dropped; a line indented by exactly 2 cells starts a paragraph, a line
       indented by 4+ cells is a heading (its own paragraph), unindented lines continue the paragraph,
       a blank line ends it. Paragraphs are converted from Braille ASCII to Unicode.
  HTML text of <p>, <h2>-<h4> and <li> elements, in order.
Pairing: each braille paragraph is matched to the print paragraph whose liblouis Grade 2 forward
translation shares the most cell trigrams with it (Jaccard, at least 0.15); consecutive braille
paragraphs with the same match are merged (a print paragraph often spans several braille paragraphs);
a merged run is kept when its similarity is >= --min-sim, its word count is within 15% of the forward
translation's, and no better run claims the same print paragraph. Pairing uses forward translation of the
print only, never any reader's output, so it does not favour a reader. Paragraphs with fewer than
--min-words print words are dropped.
Also recorded per pair: cell edit rate of the human braille against liblouis forward translation of the
print (how far human braille is from liblouis) and the share of braille words identical to liblouis's.

    python scripts/realbraille_nls.py --root data/realbraille/nls_bbr --out exp/realbraille/nls_pairs.jsonl
"""
import argparse
import difflib
import glob
import html
import json
import os
import re
import sys

sys.path.insert(0, ".")

PAGE_TOKEN = re.compile(r"(?<=\S)\s{3,}\S+\s*$")


def brf_paragraphs(text):
    paras, cur = [], []

    def flush():
        if cur:
            paras.append(" ".join(cur))
            cur.clear()

    for raw in text.replace("\r", "").replace("\f", "").split("\n"):
        line = raw.rstrip()
        if '"""' in line:                       # guide dots: table of contents
            flush()
            continue
        line = PAGE_TOKEN.sub("", line).rstrip()
        if not line.strip():
            flush()
            continue
        indent = len(line) - len(line.lstrip(" "))
        body = line.strip()
        if indent >= 4:
            flush()
            paras.append(body)
        elif indent == 2:
            flush()
            cur.append(body)
        else:
            cur.append(body)
    flush()
    return paras


def html_paragraphs(text):
    t = re.sub(r"<script.*?</script>|<style.*?</style>", "", text, flags=re.S)
    out = []
    for m in re.finditer(r"<(p|h2|h3|h4|li)\b[^>]*>(.*?)</\1>", t, flags=re.S):
        s = html.unescape(re.sub(r"<[^>]+>", " ", m.group(2)))
        s = " ".join(s.split())
        if s:
            out.append(s)
    return out


def trigrams(s):
    s = " ".join(s.split())
    return {s[i:i + 3] for i in range(len(s) - 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-sim", type=float, default=0.5)
    ap.add_argument("--min-words", type=int, default=5)
    a = ap.parse_args()
    from brltok import translate
    from brltok.cells import from_ascii, normalize

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    n_out, stats = 0, {}
    with open(a.out, "w", encoding="utf8") as f:
        for hp in sorted(glob.glob(f"{a.root}/*.html")):
            issue = os.path.basename(hp)[:-5]
            prints = [p for p in html_paragraphs(open(hp, encoding="utf8").read()) if len(p.split()) >= a.min_words]
            fw = [normalize(translate.forward_string(p, 2)) for p in prints]
            fwg = [trigrams(x) for x in fw]
            brs = []
            for part in ("a", "b"):
                bp = f"{a.root}/{issue}{part}.brf"
                for para in brf_paragraphs(open(bp, encoding="ascii", errors="replace").read()):
                    try:
                        brs.append(normalize(from_ascii(para)))
                    except ValueError:
                        continue
            # best print match per braille paragraph; consecutive braille paragraphs with the same match
            # (a print paragraph split over several braille paragraphs, e.g. a book entry) are merged
            match = []
            for b in brs:
                bg = trigrams(b)
                sims = [len(bg & g) / max(1, len(bg | g)) for g in fwg]
                j = max(range(len(sims)), key=sims.__getitem__) if sims else -1
                match.append(j if j >= 0 and sims[j] >= 0.15 else -1)
            runs, k = [], 0
            while k < len(brs):
                e = k + 1
                while e < len(brs) and match[e] == match[k]:
                    e += 1
                if match[k] >= 0:
                    runs.append((match[k], " ".join(brs[k:e])))
                k = e
            best = {}
            for j, b in runs:
                if len(b.split()) < a.min_words:
                    continue
                bg = trigrams(b)
                sim = len(bg & fwg[j]) / max(1, len(bg | fwg[j]))
                ratio = len(b.split()) / max(1, len(fw[j].split()))
                if sim >= a.min_sim and 0.85 <= ratio <= 1.15 and (j not in best or sim > best[j][1]):
                    best[j] = (b, sim)
            for j, (b, sim) in sorted(best.items()):
                p = prints[j]
                sm = difflib.SequenceMatcher(None, b, fw[j], autojunk=False)
                cell_err = 1 - 2 * sum(x.size for x in sm.get_matching_blocks()) / max(1, len(b) + len(fw[j]))
                bw, fww = b.split(), fw[j].split()
                same = sum(x.size for x in difflib.SequenceMatcher(None, bw, fww, autojunk=False).get_matching_blocks())
                f.write(json.dumps({"id": f"{issue}/{j}", "issue": issue, "braille": b, "print": p,
                                    "liblouis_forward": fw[j], "sim": round(sim, 3),
                                    "cell_diff_vs_liblouis": round(cell_err, 4),
                                    "words_same_as_liblouis": round(same / max(1, len(bw)), 4),
                                    "print_words": len(p.split())}, ensure_ascii=False) + "\n")
                n_out += 1
            stats[issue] = {"braille_paras": len(brs), "print_paras": len(prints), "pairs": len(best)}
    print(json.dumps(stats), "pairs", n_out)


if __name__ == "__main__":
    main()
