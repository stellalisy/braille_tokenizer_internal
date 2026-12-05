# Real braille beyond liblouis: NLS Braille Book Review (2026-12-04)

Report for merging into NOTES.md, RESULTS.md and the paper. liblouis 3.32.0; Qwen3-1.7B (revision
70d244cc86ccca08cf5af4e1e306ecf908b1ad5e) as print prior; Grade 2 models of revision 2
(`exp/vocab/v2/g2_scratch_local_nonw_mix`) and revision 3 (`exp/nc/g2`, dev-tuned "both" setting of
`exp/nc/g2/dev/e123_Qwen3-1.7B.json`). GPU time 3.2 h. Commits 1f97cbf (scripts, tests) and the
commit adding this report.

## Summary

- **Human-produced braille text with print exists and is free:** the NLS *Braille Book Review* is
  published as BRF (UEB Grade 2) and as print HTML. Five 2025 issues give 548 aligned paragraphs,
  73,801 print words.
- **On this real braille the readers rank as on liblouis braille.** Clean, liblouis leads slightly
  (97.5% word accuracy against 97.2% for the noisy-channel decoder). With 10% simulated OCR noise on
  the same human braille, the decoder reads 88.9% against 69.0% for liblouis (+19.9 points, 95% CI
  19.5 to 20.2) and 78.8% for the revision 2 reader.
- **Human braille is close to liblouis braille but not identical.** 1.1% of cells differ, and 3.3% of
  words. Every reader loses about 2 points on it compared with liblouis forward translation of the
  same print. Most of that is UEB typeform (italic) indicators on titles, which liblouis
  back-translation leaves as escape codes ("46the").
- **No new real English braille photos were found.** Angelina is Russian except two math worksheets;
  DSBI is Chinese braille cells without text; the BrailleBench photos are already our test set.

## Sources searched

| Source | Kind | Size | Usable for English reading? | License / provenance |
|---|---|---|---|---|
| NLS Braille Book Review, loc.gov/nls/bbr | Human-produced BRF (UEB Grade 2) + print HTML, same content | 5 issues (Jan to Oct 2025), 548 paragraph pairs, 73,801 words | **Yes, used** | U.S. government work (public domain). Files and SHA-256 in `data/realbraille/nls_bbr/` (downloaded 2026-12-04) |
| Angelina Braille Images (github.com/ilyaovodov/angelinadataset, commit e13038d) | Photos with gold cell boxes and dot patterns | 290 labelled pages | **No:** liblouis English back-translation of the gold cells finds English text only on 2 handwritten math worksheets (`handwritten/kov`); the rest is Russian. Also used earlier to measure the OCR noise profile | No license declared upstream |
| DSBI (github.com/yeluo1994/DSBI) | Scans with recto/verso dot labels | 114 pages, 6 books | **No:** Chinese braille, dot labels only, no text | Research dataset |
| BrailleBench real images (Kartik0806/BrailleBench) | Photos with print labels | 401 | Already our real-photo test set | as before |
| APH public-domain BRFs (Alice, Treasure Island, Wizard of Oz) | Transcribed BRF | | Not obtained: the APH page now returns "Page not found"; APH says these were made with BrailleBlaster (liblouis-based) anyway | |
| Bookshare, NLS BARD, Sao Mai library | Human-transcribed BRF | large | Not used: membership or login required | |

`scripts/realbraille_angelina.py` rebuilds gold-cell lines with the recognizer's layout rules and
detects English pages (`exp/realbraille/angelina_gold.jsonl`); kept for the record.

## Method (NLS)

- `scripts/realbraille_nls.py` parses each BRF and HTML issue and pairs the paragraphs:
  - **BRF:** strip page-number tokens, drop table-of-contents lines, rebuild paragraphs from
    indentation, convert to Unicode.
  - **HTML:** take `<p>`, `<h2>`–`<h4>` and `<li>` text.
  - **Pairing:** each braille paragraph is matched to the print paragraph whose liblouis Grade 2
    *forward* translation shares the most cell trigrams with it. Consecutive braille paragraphs with
    the same match are merged, since a print paragraph (a book entry) spans several braille
    paragraphs. A pair is kept when its Jaccard similarity is at least 0.5 and its word count is
    within 15% of the forward translation's.
  - Pairing never uses a reader's output, so it favours no reader.
  - Result: 548 pairs, median similarity 0.96.
- `scripts/realbraille_read.py` reads every pair three ways:
  - **human:** the published braille;
  - **human_o10:** the same braille with 10% simulated OCR-profile noise, seed `realbraille|<id>`;
  - **liblouis:** liblouis forward translation of the print, i.e. the synthetic braille our test sets
    use.

  Readers: liblouis back-translation; the revision 2 token reader; the revision 3 decoder (top
  reading, per-word, joint). Paragraphs are cut into 40-word chunks, one decoding item each.
  Per-item outputs are in `exp/realbraille/nls_read_qwen_<cond>.jsonl`.
- `scripts/realbraille_bootstrap.py --rescore` computes word accuracy and 95% bootstrap intervals
  (10,000 draws over paragraphs, seed 0), plus paired intervals for differences. Results are in
  `exp/realbraille/nls_bootstrap.json`. It rescores from the saved readings after mapping typographic
  quotes in the print to ASCII: the scorer keeps only the ASCII apostrophe, and the raw scores in the
  per-condition summaries undercount every reader by 1.2 to 1.4 points.

## Results

Word accuracy (%) with 95% bootstrap CI, 548 paragraphs, 73,801 print words:

| Reader | Human braille | Human braille + 10% OCR noise | liblouis braille of the same print |
|---|---|---|---|
| liblouis back-translation | **97.45** [97.30, 97.59] | 69.03 [68.66, 69.41] | **99.60** [99.50, 99.68] |
| Revision 2 token reader | 96.57 [96.31, 96.79] | 78.83 [78.41, 79.22] | 98.45 [98.28, 98.61] |
| Revision 3, top reading | 96.87 [96.61, 97.07] | 75.82 [75.39, 76.22] | 98.78 [98.62, 98.93] |
| Revision 3, per word | 97.18 [96.91, 97.38] | 87.85 [87.46, 88.21] | 99.11 [98.98, 99.23] |
| Revision 3, joint | 97.23 [96.98, 97.42] | **88.90** [88.53, 89.22] | 99.19 [99.07, 99.30] |

Paired differences (percentage points, 95% CI):

| Comparison | Human | Human + 10% OCR | liblouis braille |
|---|---|---|---|
| Rev. 3 joint − liblouis | −0.23 [−0.39, −0.10] | **+19.86** [19.52, 20.20] | −0.40 [−0.48, −0.33] |
| Rev. 3 joint − rev. 2 | +0.65 [0.54, 0.78] | +10.07 [9.82, 10.31] | +0.74 [0.62, 0.86] |
| Rev. 3 joint − rev. 3 top | +0.36 [0.26, 0.46] | +13.08 [12.81, 13.35] | +0.41 [0.32, 0.52] |

- **Clean human braille.** liblouis remains slightly ahead, as on liblouis braille. The gap (0.2
  points) is smaller than on liblouis braille (0.4), where liblouis reads its own output.
- **Human braille against liblouis braille of the same text.**
  - The cost is about the same for every reader: liblouis −2.2, revision 3 −2.0, revision 2 −1.9.
  - In cells, 1.1% differ from liblouis forward translation, and 96.7% of words are identical.
  - The leading liblouis errors on human braille are UEB typeform indicators around titles
    (italics), returned as escape codes: "46the", "46goodnight 46moon", "review46'". Next come
    URLs.
  - Some residual errors on every reader are alignment noise in the print: obfuscated e-mail
    addresses ("[email protected]") and differing phone numbers.
- **Real braille with simulated recognizer noise.** The decoder's gain over liblouis (+19.9) matches
  the size seen on liblouis braille under simulated noise, so the noise results are not an artefact of
  liblouis-generated test braille. The noise itself is still simulated.

## Commands

```
python scripts/realbraille_nls.py --root data/realbraille/nls_bbr --out exp/realbraille/nls_pairs.jsonl
sbatch scripts/gpu_run.sbatch python scripts/realbraille_read.py --pairs exp/realbraille/nls_pairs.jsonl --grade 2 \
    --nc-root exp/nc/g2 --dev exp/nc/g2/dev/e123_Qwen3-1.7B.json --rev2 exp/vocab/v2/g2_scratch_local_nonw_mix \
    --conds {human,human_o10,liblouis} --out exp/realbraille/nls_read_qwen_{cond}.jsonl     # jobs 568198-568200
python scripts/realbraille_bootstrap.py --rescore --inp exp/realbraille/nls_read_qwen_*.jsonl --out exp/realbraille/nls_bootstrap.json
python scripts/realbraille_angelina.py --root data/realbraille/angelina --out exp/realbraille/angelina_gold.jsonl
```

## Not done

- **No new real English photos.** Nothing public with print or text ground truth turned up beyond
  BrailleBench's.
- **The NLS braille is Grade 2 only**, and the readers ran with Qwen3-1.7B only; Llama as prior was
  not run.
- **The noise on human braille is simulated**, with the OCR profile. Real photos of these pages would
  need embossing and photographing them.
- **Grade 1 human text** (for example ICEB rulebook prose) is not added; the ICEB examples already in
  the paper are short.
