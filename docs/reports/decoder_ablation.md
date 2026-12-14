# Decoder component ablation and a question-level clean/noisy gate (2026-12-14)

Tables regenerated 2026-12-14 with single rounding: values are stored to six decimals and rounded once, half up, when printed. The first version rounded to two decimals and then to one, which moved some cells by 0.1.

**Results.**

1. **The LLM print prior carries the decoder on question answering. Removing the braille prior changes nothing measurable.** Variant (d), reader + channel + LLM prior, is within -0.7 to +0.6 points of the full decoder in all 16 cells, and no interval excludes zero.
2. **Without any LLM, the braille prior alone gives 38% to 80% of the full decoder's gain over the reader.** Variant (c) is 7.0 to 35.3 points above the liblouis pipeline in every noisy cell and 3.0 to 9.4 points below the full decoder. Against the noise-trained LoRA it leads on GSM8K under flips (+5.5, +7.5) and Grade 2 writing noise (+4.4), ties on Grade 1 writing noise, and trails under OCR noise and in every noisy CommonsenseQA cell (-3.1 to -15.2).
3. **The channel without a prior does not help.** Variant (b) is 0.0 to 4.9 points below the reader's top reading in the noisy cells (point differences), as on dev words.
4. **The clean GSM8K cost comes from the priors.** The reader alone and reader + channel match the pipeline on clean input (-0.2 to +0.5, no interval excludes zero). Each prior alone costs 0.5 to 1.9 points and the full decoder 0.8 to 2.3; in Grade 2 only the braille prior's cost is significant.
5. **A question-level gate with no LLM removes the clean cost, but loses up to 1.9 points to the plain decoder at 2% noise (section "Noise-rate curve").** Routing questions judged clean to liblouis and the rest to the full decoder gives 81.4 and 80.9 on clean GSM8K (pipeline 81.5 and 80.7; decoder 79.2 and 80.0) and leaves the 10% noise cells within 0.2 points of the decoder, except Grade 2 CommonsenseQA under OCR noise (-0.5 [-0.9, -0.2]). The gate misses 0.0 to 0.9% of noisy questions at 10% noise, 0.8 to 7.2% at 5%, and 6.2 to 28.2% at 2%.

Setting for everything below: Qwen3-1.7B (revision 70d244cc) answers, thinking off, greedy, `max_tokens` 8192; reader seed 0; k = 16; test GSM8K (1,319) and CommonsenseQA (1,221); the noisy items of `data/v2inputs`. Intervals are paired bootstrap over test items, 10,000 resamples, seed 0. "n.s." marks an interval that contains zero. liblouis 3.32.0.

## Task 1: component ablation

### Variants and their dev-tuned settings

No new tuning job was needed. `scripts/nc_dev.py` already tunes each set of priors (none, braille, LLM, both) over every likelihood form and weight on the dev tune half, and its results for reader seed 0 are in `exp/nc/g{1,2}/dev/e123_Qwen3-1.7B.json`. Each variant takes the row with the highest tune-half word accuracy for its set of priors (`brltok/nc_ablation.py`). For (c), (d), (e) this is the script's own choice. For (b) the script's own choice with no priors is the reader alone, which is variant (a), so (b) takes the best row whose likelihood contains the channel. That row sits on the edge of the grid (largest reader weight, largest channel rate): with no prior, the tuning pushes the channel out.

| Variant | Grade 1 setting | Grade 2 setting | Dev word accuracy, joint, flips / writing / OCR (G1; G2) |
|---|---|---|---|
| (a) reader top-1 | none | none | 85.8 / 85.3 / 74.7; 84.3 / 82.6 / 77.9 |
| (b) reader + channel | chain, mix 0.2, + reader 2.0 | chain, mix 0.2, + reader 2.0 | 81.4 / 80.9 / 71.0; 81.1 / 80.0 / 75.1 |
| (c) + braille prior, no LLM | chain, mix 0.2, + reader 0.5; s 0.5, braille 0.5 | chain, mix 0.1, + reader 0.25; s 0.5, braille 0.5 | 95.6 / 94.2 / 87.4; 94.0 / 92.6 / 88.1 |
| (d) + LLM prior, no braille prior | chain, mix 0.2, + reader 2.0; s 0.5, LLM 1 | chain, mix 0.2, + reader 2.0; s 0.5, LLM 1 | 97.4 / 96.0 / 89.7; 96.7 / 95.4 / 90.4 |
| (e) full | chain, mix 0.1, + reader 1.0; s 1, braille 1, LLM 1 | chain, mix 0.2, + reader 0.25; s 2, braille 1, LLM 1 | 97.6 / 96.3 / 90.7; 97.1 / 95.4 / 91.1 |

(c), (d), (e) use joint decoding (up to 4 rounds). (a) and (b) have no context term, so there is nothing to decode jointly. In (c) the LLM is never loaded. (a) and (e) are the existing `pipe_nctop` and `pipe_ncjoint` answers in `exp/nc/g{1,2}/qa_qwen_8k`; they were not rerun.

### Accuracy (%)

| Data | Gr. | Input | Pipeline | (a) reader | (b) + channel | (c) + braille prior | (d) + LLM prior | (e) full | LoRA, 3 seeds |
|---|---|---|---|---|---|---|---|---|---|
| GSM8K | 1 | clean | 81.5 | 81.8 | 81.3 | 79.8 | 79.6 | 79.2 | 86.0 |
| GSM8K | 1 | flips | 21.2 | 47.8 | 44.5 | 56.6 | 59.9 | 59.5 | 51.0 |
| GSM8K | 1 | writing | 23.5 | 43.8 | 42.1 | 53.1 | 56.9 | 56.3 | 51.1 |
| GSM8K | 1 | OCR | 26.6 | 34.0 | 33.4 | 42.5 | 49.7 | 49.4 | 50.8 |
| GSM8K | 2 | clean | 80.7 | 81.2 | 81.1 | 78.9 | 80.2 | 80.0 | 84.0 |
| GSM8K | 2 | flips | 22.9 | 44.1 | 40.9 | 54.8 | 60.5 | 59.9 | 47.3 |
| GSM8K | 2 | writing | 23.5 | 37.3 | 36.5 | 51.8 | 55.6 | 55.4 | 47.3 |
| GSM8K | 2 | OCR | 29.0 | 34.0 | 34.0 | 42.2 | 50.6 | 50.0 | 48.5 |
| CSQA | 1 | clean | 68.1 | 67.8 | 68.1 | 66.9 | 68.0 | 68.0 | 74.9 |
| CSQA | 1 | flips | 36.0 | 46.3 | 44.6 | 54.1 | 63.6 | 63.6 | 63.5 |
| CSQA | 1 | writing | 38.7 | 49.2 | 44.3 | 54.8 | 62.5 | 62.2 | 64.5 |
| CSQA | 1 | OCR | 40.2 | 43.4 | 42.4 | 49.8 | 56.9 | 56.4 | 64.9 |
| CSQA | 2 | clean | 68.1 | 67.6 | 67.6 | 67.7 | 68.5 | 68.1 | 69.4 |
| CSQA | 2 | flips | 36.8 | 45.0 | 45.0 | 54.6 | 62.0 | 62.7 | 57.8 |
| CSQA | 2 | writing | 37.3 | 47.0 | 43.9 | 53.6 | 63.0 | 62.8 | 57.8 |
| CSQA | 2 | OCR | 42.3 | 44.5 | 42.8 | 49.3 | 57.2 | 57.2 | 59.5 |

LoRA is the noise-trained plain LoRA, per-item mean over three seeds.

### Variant minus pipeline (liblouis + model)

| Data | Gr. | Input | (a) | (b) | (c) | (d) | (e) |
|---|---|---|---|---|---|---|---|
| GSM8K | 1 | clean | +0.3 [-0.4, 1.0] n.s. | -0.2 [-0.8, 0.5] n.s. | -1.7 [-2.8, -0.8] | -1.9 [-2.7, -1.1] | -2.3 [-3.3, -1.3] |
| GSM8K | 1 | flips | +26.5 [23.9, 29.2] | +23.3 [20.7, 25.9] | +35.3 [32.4, 38.1] | +38.7 [35.7, 41.5] | +38.3 [35.3, 41.2] |
| GSM8K | 1 | writing | +20.3 [17.7, 23.0] | +18.6 [16.0, 21.2] | +29.6 [26.8, 32.5] | +33.4 [30.6, 36.4] | +32.8 [29.9, 35.7] |
| GSM8K | 1 | OCR | +7.4 [5.1, 9.9] | +6.8 [4.5, 9.1] | +15.8 [13.3, 18.4] | +23.0 [20.5, 25.7] | +22.8 [20.2, 25.6] |
| GSM8K | 2 | clean | +0.5 [-0.6, 1.5] n.s. | +0.4 [-0.7, 1.4] n.s. | -1.8 [-3.2, -0.5] | -0.5 [-1.5, 0.5] n.s. | -0.8 [-1.9, 0.3] n.s. |
| GSM8K | 2 | flips | +21.2 [18.6, 23.9] | +18.0 [15.5, 20.6] | +31.9 [29.0, 34.8] | +37.6 [34.6, 40.5] | +37.0 [34.0, 40.0] |
| GSM8K | 2 | writing | +13.8 [11.2, 16.5] | +13.0 [10.7, 15.5] | +28.3 [25.5, 31.1] | +32.1 [29.3, 35.0] | +31.9 [29.1, 34.7] |
| GSM8K | 2 | OCR | +5.0 [2.7, 7.4] | +5.0 [2.7, 7.2] | +13.3 [10.5, 16.0] | +21.7 [18.8, 24.5] | +21.1 [18.3, 23.9] |
| CSQA | 1 | clean | -0.2 [-0.6, 0.0] n.s. | +0.0 [0.0, 0.0] n.s. | -1.1 [-2.1, -0.2] | -0.1 [-0.5, 0.2] n.s. | -0.1 [-0.6, 0.4] n.s. |
| CSQA | 1 | flips | +10.2 [7.0, 13.3] | +8.5 [5.6, 11.5] | +18.1 [14.9, 21.2] | +27.6 [24.2, 31.0] | +27.5 [24.1, 30.9] |
| CSQA | 1 | writing | +10.5 [7.4, 13.5] | +5.6 [2.6, 8.6] | +16.1 [12.9, 19.2] | +23.8 [20.4, 27.1] | +23.4 [20.1, 26.8] |
| CSQA | 1 | OCR | +3.2 [0.4, 6.1] | +2.2 [-0.4, 4.8] n.s. | +9.6 [6.4, 12.7] | +16.7 [13.5, 19.9] | +16.2 [13.0, 19.5] |
| CSQA | 2 | clean | -0.4 [-1.1, 0.3] n.s. | -0.4 [-1.1, 0.2] n.s. | -0.3 [-1.5, 0.9] n.s. | +0.4 [-0.2, 1.0] n.s. | +0.0 [-0.6, 0.6] n.s. |
| CSQA | 2 | flips | +8.2 [5.1, 11.3] | +8.3 [5.3, 11.1] | +17.9 [14.4, 21.1] | +25.2 [21.8, 28.7] | +26.0 [22.5, 29.4] |
| CSQA | 2 | writing | +9.7 [6.7, 12.6] | +6.6 [3.7, 9.4] | +16.2 [12.9, 19.5] | +25.6 [22.3, 29.0] | +25.5 [22.0, 28.8] |
| CSQA | 2 | OCR | +2.2 [-0.6, 4.8] n.s. | +0.5 [-2.1, 3.0] n.s. | +7.0 [3.9, 10.1] | +15.0 [11.8, 18.2] | +15.0 [11.8, 18.2] |

### Variant minus full decoder

| Data | Gr. | Input | (a) | (b) | (c) | (d) |
|---|---|---|---|---|---|---|
| GSM8K | 1 | clean | +2.6 [1.5, 3.6] | +2.1 [1.0, 3.3] | +0.5 [-0.6, 1.7] n.s. | +0.4 [-0.7, 1.4] n.s. |
| GSM8K | 1 | flips | -11.8 [-14.4, -9.2] | -15.0 [-17.7, -12.4] | -3.0 [-4.8, -1.1] | +0.4 [-1.0, 1.8] n.s. |
| GSM8K | 1 | writing | -12.5 [-14.9, -10.0] | -14.3 [-16.7, -11.8] | -3.2 [-5.1, -1.3] | +0.6 [-0.9, 2.1] n.s. |
| GSM8K | 1 | OCR | -15.4 [-18.0, -12.7] | -16.0 [-18.7, -13.3] | -7.0 [-9.1, -4.9] | +0.2 [-1.5, 2.0] n.s. |
| GSM8K | 2 | clean | +1.2 [-0.1, 2.5] n.s. | +1.1 [-0.2, 2.4] n.s. | -1.1 [-2.4, 0.3] n.s. | +0.2 [-0.8, 1.3] n.s. |
| GSM8K | 2 | flips | -15.8 [-18.4, -13.0] | -19.0 [-21.7, -16.2] | -5.1 [-7.1, -3.2] | +0.6 [-1.0, 2.2] n.s. |
| GSM8K | 2 | writing | -18.1 [-20.8, -15.5] | -18.9 [-21.5, -16.2] | -3.6 [-5.5, -1.7] | +0.2 [-1.2, 1.7] n.s. |
| GSM8K | 2 | OCR | -16.1 [-18.7, -13.4] | -16.1 [-18.7, -13.4] | -7.8 [-9.9, -5.8] | +0.6 [-1.1, 2.4] n.s. |
| CSQA | 1 | clean | -0.2 [-0.7, 0.4] n.s. | +0.1 [-0.4, 0.6] n.s. | -1.1 [-2.0, -0.1] | +0.0 [-0.5, 0.5] n.s. |
| CSQA | 1 | flips | -17.3 [-20.2, -14.4] | -19.0 [-22.0, -16.0] | -9.4 [-11.8, -7.0] | +0.1 [-1.0, 1.1] n.s. |
| CSQA | 1 | writing | -12.9 [-15.9, -10.0] | -17.9 [-21.0, -14.7] | -7.4 [-9.6, -5.2] | +0.3 [-0.7, 1.4] n.s. |
| CSQA | 1 | OCR | -13.0 [-16.1, -9.9] | -14.0 [-17.1, -10.9] | -6.6 [-9.3, -4.0] | +0.5 [-1.1, 2.0] n.s. |
| CSQA | 2 | clean | -0.4 [-1.2, 0.4] n.s. | -0.4 [-1.2, 0.4] n.s. | -0.3 [-1.6, 0.9] n.s. | +0.4 [-0.1, 1.0] n.s. |
| CSQA | 2 | flips | -17.8 [-20.8, -14.7] | -17.7 [-21.0, -14.4] | -8.1 [-10.6, -5.7] | -0.7 [-2.0, 0.6] n.s. |
| CSQA | 2 | writing | -15.8 [-18.8, -12.8] | -18.9 [-21.9, -15.8] | -9.3 [-11.6, -6.9] | +0.2 [-1.1, 1.3] n.s. |
| CSQA | 2 | OCR | -12.8 [-15.9, -9.7] | -14.5 [-17.5, -11.5] | -7.9 [-10.6, -5.2] | +0.0 [-1.8, 1.8] n.s. |

### Variant minus the three-seed noise-trained LoRA

| Data | Gr. | Input | (c) | (d) | (e) |
|---|---|---|---|---|---|
| GSM8K | 1 | clean | -6.3 [-8.2, -4.3] | -6.4 [-8.5, -4.4] | -6.8 [-8.8, -4.8] |
| GSM8K | 1 | flips | +5.5 [3.0, 8.0] | +8.8 [6.4, 11.3] | +8.5 [6.0, 10.9] |
| GSM8K | 1 | writing | +2.0 [-0.4, 4.4] n.s. | +5.8 [3.3, 8.3] | +5.2 [2.8, 7.6] |
| GSM8K | 1 | OCR | -8.4 [-10.8, -6.0] | -1.2 [-3.5, 1.2] n.s. | -1.4 [-3.9, 1.1] n.s. |
| GSM8K | 2 | clean | -5.1 [-7.2, -3.0] | -3.8 [-5.9, -1.7] | -4.0 [-6.1, -1.9] |
| GSM8K | 2 | flips | +7.5 [5.1, 10.0] | +13.2 [10.8, 15.6] | +12.6 [10.1, 15.1] |
| GSM8K | 2 | writing | +4.4 [2.0, 6.9] | +8.3 [5.9, 10.8] | +8.1 [5.7, 10.6] |
| GSM8K | 2 | OCR | -6.3 [-8.6, -4.0] | +2.1 [-0.2, 4.5] n.s. | +1.5 [-0.8, 3.9] n.s. |
| CSQA | 1 | clean | -8.0 [-10.5, -5.6] | -6.9 [-9.3, -4.6] | -6.9 [-9.3, -4.6] |
| CSQA | 1 | flips | -9.4 [-12.3, -6.5] | +0.1 [-2.8, 3.0] n.s. | +0.0 [-2.9, 2.9] n.s. |
| CSQA | 1 | writing | -9.7 [-12.6, -6.9] | -2.0 [-4.8, 0.7] n.s. | -2.4 [-5.1, 0.4] n.s. |
| CSQA | 1 | OCR | -15.2 [-18.2, -12.0] | -8.0 [-10.9, -5.2] | -8.5 [-11.4, -5.7] |
| CSQA | 2 | clean | -1.7 [-4.3, 0.9] n.s. | -1.0 [-3.5, 1.6] n.s. | -1.4 [-3.8, 1.2] n.s. |
| CSQA | 2 | flips | -3.1 [-6.2, -0.1] | +4.2 [1.3, 7.2] | +5.0 [2.0, 7.9] |
| CSQA | 2 | writing | -4.3 [-7.3, -1.3] | +5.2 [2.3, 7.9] | +5.0 [2.1, 7.8] |
| CSQA | 2 | OCR | -10.2 [-13.3, -7.1] | -2.2 [-5.1, 0.6] n.s. | -2.2 [-5.1, 0.7] n.s. |

### Relative effect sizes

Recovered is (variant - pipeline) / (print - pipeline), with print 83.0 (GSM8K) and 68.3 (CommonsenseQA). The last column is (variant - a) / (e - a).

| Data | Gr. | Input | recovered a / b / c / d / e | share of (e) minus (a): b / c / d |
|---|---|---|---|---|
| GSM8K | 1 | flips | 43 / 38 / 57 / 63 / 62 | -28 / 75 / 103 |
| GSM8K | 1 | writing | 34 / 31 / 50 / 56 / 55 | -14 / 75 / 105 |
| GSM8K | 1 | OCR | 13 / 12 / 28 / 41 / 40 | -4 / 55 / 101 |
| GSM8K | 2 | flips | 35 / 30 / 53 / 63 / 62 | -20 / 68 / 104 |
| GSM8K | 2 | writing | 23 / 22 / 48 / 54 / 54 | -4 / 80 / 101 |
| GSM8K | 2 | OCR | 9 / 9 / 25 / 40 / 39 | 0 / 51 / 104 |
| CSQA | 1 | flips | 32 / 26 / 56 / 86 / 85 | -10 / 45 / 100 |
| CSQA | 1 | writing | 35 / 19 / 54 / 80 / 79 | -38 / 43 / 103 |
| CSQA | 1 | OCR | 11 / 8 / 34 / 59 / 58 | -8 / 49 / 104 |
| CSQA | 2 | flips | 26 / 26 / 57 / 80 / 82 | 0 / 54 / 96 |
| CSQA | 2 | writing | 31 / 21 / 52 / 83 / 82 | -20 / 41 / 101 |
| CSQA | 2 | OCR | 8 / 2 / 27 / 58 / 58 | -13 / 38 / 100 |

- The LLM prior alone reaches 96% to 105% of the full decoder's gain over the reader. The braille prior alone reaches 51% to 80% on GSM8K and 38% to 54% on CommonsenseQA.
- On dev words the braille prior added 1.2 points on top of the LLM (93.2 to 94.4, per-word rescoring; 0.0 to 1.0 with joint decoding). On test QA that difference is not visible: (d) minus (e) averages +0.25 over the 16 cells.
- The reader's top reading alone is 2.2 to 26.5 points above the pipeline under noise, (liblouis emits escape sequences such as `\456/` for cells it cannot translate; the reader outputs letters).

### Clean input

Words changed from the reader's top reading on clean GSM8K, of 61,005: Grade 1 (b) 17, (c) 332, (d) 117, (e) 159; Grade 2 (b) 16, (c) 792, (d) 513, (e) 538. The braille prior alone rewrites more clean words than the LLM alone and costs as much or more: on clean GSM8K (c) is -1.7 [-2.8, -0.8] and -1.8 [-3.2, -0.5] against the pipeline, (d) is -1.9 [-2.7, -1.1] and -0.5 [-1.5, 0.5]. (c) is also the only variant with a clean CommonsenseQA cost (Grade 1, -1.1 [-2.1, -0.2]).

### Decoding time per question (seconds, one H200)

All five variants on the same first 100 questions of each cell, in one job per grade, with the LLM score cache emptied before each variant (`--limit 100`). (a) is the reader's beam search alone; the others include candidate building (reader, translator, word prior, channel) plus their decoding. Model loading is excluded. In these runs (e) reproduced the stored full-decoder outputs exactly (0 of 1,600 questions differ).

| Gr. | Data | Input | Items | (a) | (b) | (c) | (d) | (e) | words changed b / c / d / e | e identical to stored |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | GSM8K | clean | 100 | 0.053 | 0.188 | 0.780 | 0.938 | 1.515 | 0 / 15 / 8 / 7 | yes |
| 1 | GSM8K | flips | 100 | 0.048 | 0.234 | 0.829 | 2.009 | 2.507 | 278 / 505 / 500 / 518 | yes |
| 1 | GSM8K | writing | 100 | 0.048 | 0.231 | 0.829 | 2.025 | 2.497 | 250 / 555 / 577 / 595 | yes |
| 1 | GSM8K | OCR | 100 | 0.045 | 0.225 | 0.815 | 2.336 | 2.827 | 297 / 774 / 800 / 833 | yes |
| 1 | CSQA | clean | 100 | 0.032 | 0.124 | 0.164 | 0.399 | 0.438 | 0 / 33 / 4 / 7 | yes |
| 1 | CSQA | flips | 100 | 0.031 | 0.144 | 0.228 | 0.782 | 0.811 | 163 / 337 / 391 / 389 | yes |
| 1 | CSQA | writing | 100 | 0.031 | 0.148 | 0.229 | 0.803 | 0.815 | 137 / 320 / 346 / 352 | yes |
| 1 | CSQA | OCR | 100 | 0.031 | 0.148 | 0.228 | 0.913 | 0.920 | 167 / 457 / 503 / 536 | yes |
| 2 | GSM8K | clean | 100 | 0.054 | 0.179 | 0.645 | 1.047 | 1.491 | 1 / 34 / 24 / 26 | yes |
| 2 | GSM8K | flips | 100 | 0.050 | 0.210 | 0.681 | 1.992 | 2.446 | 226 / 571 / 564 / 583 | yes |
| 2 | GSM8K | writing | 100 | 0.050 | 0.213 | 0.691 | 2.101 | 2.482 | 211 / 620 / 615 / 626 | yes |
| 2 | GSM8K | OCR | 100 | 0.055 | 0.219 | 0.688 | 2.251 | 2.817 | 200 / 727 / 677 / 720 | yes |
| 2 | CSQA | clean | 100 | 0.032 | 0.121 | 0.188 | 0.420 | 0.482 | 2 / 59 / 18 / 20 | yes |
| 2 | CSQA | flips | 100 | 0.031 | 0.140 | 0.207 | 0.764 | 0.816 | 145 / 361 / 362 / 364 | yes |
| 2 | CSQA | writing | 100 | 0.034 | 0.141 | 0.208 | 0.800 | 0.838 | 143 / 364 / 381 / 391 | yes |
| 2 | CSQA | OCR | 100 | 0.033 | 0.137 | 0.203 | 0.879 | 0.915 | 146 / 463 / 456 / 477 | yes |

- (c) takes 0.65 to 0.83 s per GSM8K question and 0.16 to 0.23 s per CommonsenseQA question: 3.0 to 4.5 times faster than the full decoder under noise, 1.9 to 2.7 times on clean input.
- (d) saves 15% to 38% of the full decoder's time on GSM8K and 1% to 13% on CommonsenseQA.
- The braille prior is slow on long questions because the cell LM rescoring runs the whole question once per candidate; it has no cache.

On the full test sets (`decode_meta_*.json`; (e) is the original decode job, which also ran a per-word pass and covers both datasets in one number):

| Gr. | Data | Input | Items | (a) | (b) | (c) | (d) | (e), original job, both datasets | words | changed b / c / d |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | GSM8K | clean | 1319 | 0.057 | 0.122 | 0.758 | 0.951 | 1.1291 | 61005 | 17 / 332 / 117 |
| 1 | GSM8K | flips | 1319 | 0.053 | 0.154 | 0.781 | 2.133 | 1.8622 | 61005 | 3340 / 6725 / 6694 |
| 1 | GSM8K | writing | 1319 | 0.055 | 0.164 | 0.807 | 2.231 | 1.9685 | 61005 | 3461 / 7294 / 7357 |
| 1 | GSM8K | OCR | 1319 | 0.054 | 0.162 | 0.785 | 2.665 | 2.2555 | 61005 | 3885 / 10076 / 10258 |
| 1 | CSQA | clean | 1221 | 0.035 | 0.077 | 0.159 | 0.349 | 1.1291 | 31289 | 21 / 376 / 83 |
| 1 | CSQA | flips | 1221 | 0.034 | 0.092 | 0.171 | 0.740 | 1.8622 | 31289 | 1926 / 3683 / 4225 |
| 1 | CSQA | writing | 1221 | 0.035 | 0.102 | 0.184 | 0.763 | 1.9685 | 31289 | 1945 / 3995 / 4516 |
| 1 | CSQA | OCR | 1221 | 0.041 | 0.102 | 0.184 | 0.913 | 2.2555 | 31289 | 2164 / 5750 / 6367 |
| 2 | GSM8K | clean | 1319 | 0.055 | 0.143 | 0.653 | 1.135 | 1.1618 | 61005 | 16 / 792 / 513 |
| 2 | GSM8K | flips | 1319 | 0.055 | 0.184 | 0.688 | 2.254 | 2.0157 | 61005 | 3006 / 7993 / 8094 |
| 2 | GSM8K | writing | 1319 | 0.060 | 0.182 | 0.692 | 3.960 | 1.8776 | 61005 | 2907 / 8348 / 8200 |
| 2 | GSM8K | OCR | 1319 | 0.055 | 0.180 | 0.678 | 2.477 | 2.0591 | 61005 | 2778 / 9943 / 9397 |
| 2 | CSQA | clean | 1221 | 0.034 | 0.089 | 0.156 | 0.371 | 1.1618 | 31289 | 18 / 689 / 193 |
| 2 | CSQA | flips | 1221 | 0.035 | 0.108 | 0.175 | 0.750 | 2.0157 | 31289 | 1745 / 4489 / 4678 |
| 2 | CSQA | writing | 1221 | 0.040 | 0.117 | 0.186 | 1.159 | 1.8776 | 31289 | 1730 / 4467 / 4497 |
| 2 | CSQA | OCR | 1221 | 0.034 | 0.117 | 0.184 | 0.828 | 2.0591 | 31289 | 1887 / 5420 / 5600 |

The Grade 2 writing-noise (d) job (628348) ran about twice as slow as its siblings on the same work (3.96 s against 2.2 to 2.5 s per GSM8K question); its outputs are complete, its time is an outlier.

## Task 2: clean-versus-noisy gate at the question level

### Detector

Signals per question (question plus answer choices), none using an LLM (`brltok/nc_qgate.py`):

- **lm**: mean log-probability per cell under the braille cell LM;
- **rt**: share of braille words that liblouis back-translation followed by forward translation does not reproduce;
- **dis**: share of words where the reader's top reading differs from the liblouis back-translation.

Dev: 500 GSM8K and 500 CommonsenseQA questions from the train splits (seed `nc-qgate-dev`), brailled with liblouis in the test layout (choices as "A) text"), clean and at 2, 5, 10% flips, writing and OCR noise (seeds `nc-qgate|{ds}|g{g}|{profile}|{rate}|{i}`): 10,000 questions per grade. The label is "the braille differs from its clean braille", so the few questions that drew no corruption at 2% count as clean. Each detector is one threshold fit on dev to maximise balanced accuracy; the gate is the detector with the highest dev balanced accuracy. Nothing in the detector was changed after the test numbers were seen.

| Detector | G1 rule | G1 dev / test balanced accuracy | G2 rule | G2 dev / test balanced accuracy |
|---|---|---|---|---|
| cell LM mean log-probability per cell | noisy if < -2.0518 | 73.5 / 72.1 | noisy if < -1.2978 | 66.1 / 65.8 |
| liblouis round-trip mismatch share | noisy if > 0.0042 | 88.6 / 88.9 | noisy if > 0.0042 | 82.6 / 82.2 |
| reader against liblouis disagreement share | noisy if > 0.0136 | 97.2 / 97.2 | noisy if > 0.0200 | 90.4 / 90.3 |
| logistic combination of the three | noisy if > -1.2745 | 96.7 / 96.8 | noisy if > -0.8824 | 91.1 / 91.2 |

Chosen: Grade 1 the reader-against-liblouis disagreement alone (about one disagreeing word in 73); Grade 2 the logistic combination (weights on standardized lm, rt, dis: -0.16, 1.48, 2.84).

- **The cell LM signal does not work as a question-level detector** (66% to 74%). Its per-cell log-probability depends more on the dataset than on noise: clean CommonsenseQA questions with their "A)" choices score lower (median -1.85 in Grade 1) than GSM8K questions at 5% flips (-1.65).
- **The round trip misses many noisy questions** (82% to 89%): liblouis back-translates most corrupted cells to something it then re-brailles identically. It never fires on clean dev input.
- The reader disagreement is the useful signal. It costs one reader pass (0.03 to 0.06 s per question), which the decoder needs anyway.

### Detection on test

Test inputs: the stored clean, 10% flips, 5 and 10% writing and OCR files, plus 2 and 5% flips and 2% writing and OCR generated with the seed schemes of the stored files (the regenerated 10% and 5% files match the stored ones exactly). 2,540 questions per row. "Missed" is the share of changed questions judged clean (false negatives); "false alarms" counts unchanged questions judged noisy (false positives).

| Input | Changed questions, G1 / G2 | Judged noisy %, G1 | Missed %, G1 | False alarms, G1 | Judged noisy %, G2 | Missed %, G2 | False alarms, G2 |
|---|---|---|---|---|---|---|---|
| clean | 0 / 0 | 1.7 |  | 42 of 2540 | 9.7 |  | 247 of 2540 |
| 2% flips | 2374 / 2269 | 87.8 | 6.2 (147) | 4 of 166 | 76.0 | 16.1 (366) | 28 of 271 |
| 5% flips | 2538 / 2528 | 99.1 | 0.8 (20) | 0 of 2 | 96.7 | 2.9 (74) | 1 of 12 |
| 10% flips | 2539 / 2540 | 100.0 | 0.0 (0) | 0 of 1 | 99.8 | 0.2 (6) | 0 of 0 |
| 2% writing | 2327 / 2236 | 83.9 | 8.5 (198) | 2 of 213 | 72.9 | 18.4 (411) | 27 of 304 |
| 5% writing | 2533 / 2519 | 98.7 | 1.0 (26) | 0 of 7 | 95.3 | 3.9 (99) | 0 of 21 |
| 10% writing | 2540 / 2539 | 100.0 | 0.0 (1) | 0 of 0 | 99.8 | 0.2 (4) | 0 of 1 |
| 2% OCR | 2364 / 2247 | 77.4 | 17.0 (402) | 4 of 176 | 64.4 | 28.2 (634) | 24 of 293 |
| 5% OCR | 2533 / 2527 | 96.0 | 3.7 (94) | 0 of 7 | 92.4 | 7.2 (181) | 1 of 13 |
| 10% OCR | 2539 / 2540 | 99.7 | 0.2 (6) | 0 of 1 | 99.1 | 0.9 (24) | 0 of 0 |

False-positive rate on clean input: 1.7% (Grade 1) and 9.7% (Grade 2). Overall test balanced accuracy 97.2% and 91.2%, equal to dev.

### End to end (rules if judged clean, full decoder otherwise)

From the stored per-item answers; no new answering. "Oracle gate" routes by the true label.

| Gr. | Data | Input | Pipeline | Decoder | Gated | To decoder % | Gated minus pipeline | Gated minus decoder | Oracle gate |
|---|---|---|---|---|---|---|---|---|---|
| 1 | GSM8K | clean | 81.5 | 79.2 | 81.4 | 1.2 | -0.1 [-0.2, 0.0] n.s. | +2.2 [1.2, 3.3] | 81.5 |
| 1 | GSM8K | flips | 21.2 | 59.5 | 59.5 | 99.9 | +38.3 [35.3, 41.2] | +0.0 [0.0, 0.0] n.s. | 59.5 |
| 1 | GSM8K | writing | 23.5 | 56.3 | 56.3 | 100.0 | +32.8 [29.9, 35.7] | +0.0 [0.0, 0.0] n.s. | 56.3 |
| 1 | GSM8K | OCR | 26.6 | 49.4 | 49.4 | 99.8 | +22.8 [20.2, 25.6] | +0.0 [0.0, 0.0] n.s. | 49.4 |
| 1 | CSQA | clean | 68.1 | 68.0 | 68.1 | 2.1 | +0.0 [0.0, 0.0] n.s. | +0.1 [-0.4, 0.6] n.s. | 68.1 |
| 1 | CSQA | flips | 36.0 | 63.6 | 63.6 | 100.0 | +27.5 [24.1, 30.9] | +0.0 [0.0, 0.0] n.s. | 63.6 |
| 1 | CSQA | writing | 38.7 | 62.2 | 62.2 | 99.9 | +23.4 [20.1, 26.8] | +0.0 [0.0, 0.0] n.s. | 62.2 |
| 1 | CSQA | OCR | 40.2 | 56.4 | 56.3 | 99.7 | +16.1 [12.9, 19.3] | -0.1 [-0.2, 0.0] n.s. | 56.4 |
| 2 | GSM8K | clean | 80.7 | 80.0 | 80.9 | 10.8 | +0.2 [-0.4, 0.7] n.s. | +0.9 [0.0, 1.9] n.s. | 80.7 |
| 2 | GSM8K | flips | 22.9 | 59.9 | 59.9 | 99.8 | +37.0 [34.0, 40.0] | +0.0 [0.0, 0.0] n.s. | 59.9 |
| 2 | GSM8K | writing | 23.5 | 55.4 | 55.4 | 99.8 | +31.9 [29.1, 34.7] | +0.0 [0.0, 0.0] n.s. | 55.4 |
| 2 | GSM8K | OCR | 29.0 | 50.0 | 49.9 | 99.2 | +20.9 [18.1, 23.7] | -0.2 [-0.5, 0.2] n.s. | 50.0 |
| 2 | CSQA | clean | 68.1 | 68.1 | 68.1 | 8.5 | +0.0 [-0.2, 0.2] n.s. | +0.0 [-0.5, 0.5] n.s. | 68.1 |
| 2 | CSQA | flips | 36.8 | 62.7 | 62.7 | 99.8 | +25.9 [22.4, 29.3] | -0.1 [-0.2, 0.0] n.s. | 62.7 |
| 2 | CSQA | writing | 37.3 | 62.8 | 62.8 | 99.8 | +25.5 [22.1, 28.8] | +0.0 [-0.2, 0.2] n.s. | 62.8 |
| 2 | CSQA | OCR | 42.3 | 57.2 | 56.8 | 98.9 | +14.5 [11.3, 17.6] | -0.5 [-0.9, -0.2] | 57.2 |

- **Clean:** the gated system is level with the pipeline in all four cells and 2.2 points above the decoder on Grade 1 GSM8K. Grade 2 GSM8K gains 0.9 over the decoder, interval [0.0, 1.9].
- **10% noise:** identical to the decoder or at most 0.2 below in 11 of 12 cells. The one significant loss is Grade 2 CommonsenseQA under OCR noise, -0.5 [-0.9, -0.2]: 24 noisy questions were sent to liblouis.
- In Grade 2 the 9.7% false alarms on clean input are harmless: those questions go to the decoder, which answers them as well as the pipeline does.

The same gate in front of variant (c) gives a system with no LLM in reading at all:

| Gr. | Data | Input | Pipeline | Decoder | Gated | To decoder % | Gated minus pipeline | Gated minus decoder | Oracle gate |
|---|---|---|---|---|---|---|---|---|---|
| 1 | GSM8K | clean | 81.5 | 79.8 | 81.3 | 1.2 | -0.2 [-0.4, 0.0] n.s. | +1.6 [0.6, 2.6] | 81.5 |
| 1 | GSM8K | flips | 21.2 | 56.6 | 56.6 | 99.9 | +35.3 [32.4, 38.1] | +0.0 [0.0, 0.0] n.s. | 56.6 |
| 1 | GSM8K | writing | 23.5 | 53.1 | 53.1 | 100.0 | +29.6 [26.8, 32.5] | +0.0 [0.0, 0.0] n.s. | 53.1 |
| 1 | GSM8K | OCR | 26.6 | 42.5 | 42.5 | 99.8 | +15.8 [13.3, 18.4] | +0.0 [0.0, 0.0] n.s. | 42.5 |
| 1 | CSQA | clean | 68.1 | 66.9 | 68.0 | 2.1 | -0.1 [-0.2, 0.0] n.s. | +1.1 [0.2, 2.0] | 68.1 |
| 1 | CSQA | flips | 36.0 | 54.1 | 54.1 | 100.0 | +18.1 [14.9, 21.2] | +0.0 [0.0, 0.0] n.s. | 54.1 |
| 1 | CSQA | writing | 38.7 | 54.8 | 54.8 | 99.9 | +16.1 [12.9, 19.2] | +0.0 [0.0, 0.0] n.s. | 54.8 |
| 1 | CSQA | OCR | 40.2 | 49.8 | 49.8 | 99.7 | +9.6 [6.4, 12.7] | +0.0 [0.0, 0.0] n.s. | 49.8 |
| 2 | GSM8K | clean | 80.7 | 78.9 | 81.0 | 10.8 | +0.3 [-0.3, 1.0] n.s. | +2.1 [1.0, 3.3] | 80.7 |
| 2 | GSM8K | flips | 22.9 | 54.8 | 54.8 | 99.8 | +31.9 [29.0, 34.8] | +0.0 [0.0, 0.0] n.s. | 54.8 |
| 2 | GSM8K | writing | 23.5 | 51.8 | 51.8 | 99.8 | +28.3 [25.5, 31.1] | +0.0 [0.0, 0.0] n.s. | 51.8 |
| 2 | GSM8K | OCR | 29.0 | 42.2 | 42.0 | 99.2 | +13.0 [10.4, 15.7] | -0.2 [-0.6, 0.1] n.s. | 42.2 |
| 2 | CSQA | clean | 68.1 | 67.7 | 68.2 | 8.5 | +0.2 [-0.3, 0.7] n.s. | +0.5 [-0.6, 1.6] n.s. | 68.1 |
| 2 | CSQA | flips | 36.8 | 54.6 | 54.6 | 99.8 | +17.9 [14.4, 21.1] | +0.0 [0.0, 0.0] n.s. | 54.6 |
| 2 | CSQA | writing | 37.3 | 53.6 | 53.6 | 99.8 | +16.2 [12.8, 19.5] | +0.0 [-0.2, 0.2] n.s. | 53.6 |
| 2 | CSQA | OCR | 42.3 | 49.3 | 49.1 | 98.9 | +6.8 [3.7, 9.8] | -0.2 [-0.6, 0.0] n.s. | 49.3 |

## Not done, and what did not work

- Gated accuracy at 2% and 5% noise was not part of this section; it is measured in "Noise-rate curve" below, where the gate loses up to 1.9 points to the plain decoder at 2%.
- Reader seed 0 only, Qwen3-1.7B only. Seeds 1 and 2 and Llama were not run.
- The cell LM likelihood alone and the round trip alone are poor detectors (above).
- The dev set brailles print with our liblouis. On test, 80.3% of clean GSM8K spans (99.99% for CommonsenseQA) equal the liblouis forward translation of their print text, so the released GSM8K braille differs somewhat from the dev layout. Detection on test equals dev all the same.
- Beam search is not bit-reproducible: in 5 decode cells one question's reader top reading differs from the stored `pipe_nctop` file, so (a) and the new variants can start from different candidates for one question in such a cell.
- Two no-LLM decode jobs were cancelled and split to stay inside their time limit, and one backup job was cancelled after 2 minutes. All 48 decoded files and all 48 answer files are full length. Seven decode jobs and one timing job show FAILED in Slurm from the vLLM teardown abort after their outputs were written.

## Reproduce

```
bash scripts/nc_ablation_submit.sh decode     # variants b, c (no LLM) and d, per grade and condition
bash scripts/nc_ablation_submit.sh timing     # all variants on the first 100 questions per cell
bash scripts/nc_ablation_submit.sh answer     # phaseA_eval.py, --max-tokens 8192 --max-model-len 10240
python scripts/nc_qgate_features.py --root exp/nc/g{1,2} --split {dev,test} --out exp/nc/g{1,2}/qgate
python scripts/nc_ablation_ci.py --out exp/nc/ablation/ci.json
python scripts/nc_qgate.py --out exp/nc/ablation/qgate.json
python scripts/nc_ablation_tables.py > exp/nc/ablation/tables.md
```

- Decoded inputs: `exp/nc/g{1,2}/inputs_abl/{gsm8k,commonsenseqa}/pipe_nc{b,c,d}_g{g}_{p0,p10,w10,o10}.jsonl`, settings and timings in `exp/nc/g{1,2}/inputs_abl/decode_meta_*.json`.
- Answers: `exp/nc/g{1,2}/qa_abl_8k` (b, c, d); `exp/nc/g{1,2}/qa_qwen_8k` (a = `pipe_nctop`, e = `pipe_ncjoint`, existing); pipeline `exp/v2llm/print_pipe`; LoRA `exp/phaseC/g{1,2}_plainnz_lora_s{0,1,2}/eval`.
- Gate: `exp/nc/g{1,2}/qgate/{dev,test}_features.jsonl`; fit and evaluation `exp/nc/ablation/qgate.json`. Intervals `exp/nc/ablation/ci.json`.
- Jobs: decode 628340 to 628349, 628379, 628380, 628421, 628422; timing 628350, 628351; gate features 628360 to 628363; answering 628504, 628505, 628599, 628600, 628617, 628618.
- Code commits bb47da8 (decode), 1f13ac1 (gate), 4601669 (intervals, tables); every result file records its own command, commit and Slurm job. Tests: `tests/test_nc_ablation.py`, `tests/test_nc_qgate.py`.
- GPU time: 13.6 hours (LLM-prior decoding 8.8, no-LLM decoding 2.7, timing runs 1.4, answering 0.5, gate features 0.2). The gate fit and all intervals ran on CPU.

## Noise-rate curve: 0, 2, 5, 10% (added 2026-12-14)

**Results.**

1. **At 2% noise the gate loses to the plain decoder in Grade 2.** Gated minus decoder is -0.7 to -1.9 points and significant in five of the six Grade 2 cells at 2% (largest: GSM8K under OCR noise, -1.9 [-3.2, -0.6]); in Grade 1 it is significant in one of six (CommonsenseQA flips, -0.9 [-1.6, -0.2]). At 5% one of twelve cells is significant (Grade 2 GSM8K writing, -0.8 [-1.4, -0.4]), at 10% one of twelve (Grade 2 CommonsenseQA OCR, -0.5, reported above).
2. **So the gate pays in Grade 1 and not in Grade 2.** Grade 1: +2.2 on clean GSM8K against at most -0.9 at 2%. Grade 2: +0.9 [0.0, 1.9] on clean GSM8K against -0.2 to -1.9 at 2%.
3. **The gate sends 4.5% to 33.5% of noisy questions to liblouis at 2%, 0.4% to 7.3% at 5%, and at most 1.1% at 10%.** On those questions the decoder would have scored higher than liblouis in most cells (for example 72.0 against 65.4 on the 407 missed Grade 2 GSM8K questions at 2% OCR noise).
4. **Both decoder systems stay far above the pipeline at every rate.** The pipeline loses 17 to 20 GSM8K points at 2% noise alone (81.5 to 61.4 through 64.5). The decoder is 4.8 to 14.1 points above it at 2% and 8.7 to 28.3 at 5%, the gated system 4.4 to 13.7 and 8.2 to 28.1; every interval excludes zero.
5. **The noise-trained LoRA is ahead at low noise; the decoder's lead appears only from 5%.** At 0 and 2% the LoRA leads the gated system in every Grade 1 cell (3.4 to 7.4 points) and ties or leads in Grade 2. At 5% the gated system leads on Grade 2 GSM8K under flips and writing noise (+4.1, +3.4) and the rest are ties or LoRA leads. The leads at 10% under flips and writing noise are the ones already reported. Under OCR noise and on Grade 1 CommonsenseQA the decoder never leads at any rate.

Setting as above: Qwen3-1.7B answers at 8192 tokens, reader seed 0, paired bootstrap with 10,000 resamples and seed 0. The gate is the one fit above, read from `exp/nc/ablation/qgate.json`; nothing was refit.

### What was run and what was reused

- **Inputs** (`scripts/nc_curve_inputs.py`, `data/curve_inputs`): flips at 2 and 5% and writing and OCR noise at 5% already existed (`data/phaseA`, `data/v2inputs`) and are linked. Writing and OCR noise at 2% was generated with the code and seed scheme of `scripts/v2_build_inputs.py`; the same code at 5% reproduces the stored files exactly. The Braille ASCII form for the LoRA was written for the four writing and OCR conditions. All 24 braille files were checked, span for span, against the items the gate features were computed on.
- **Decoder:** new decodes for the six conditions, both grades (`scripts/nc_ablation_decode.py --variants e`, which reproduced the stored full-decoder outputs on 1,600 questions above), answered with the existing command.
- **Pipeline:** new answers for flips at 2 and 5% and writing and OCR noise at 2%; 5% writing and OCR reused from `exp/v2llm/print_pipe`. Phase A has pipeline answers for flips at 2 and 5% (`exp/phaseA/qwen3-1.7b-8k`), made with the same code and prompts. Its stored clean CommonsenseQA score of 47.4 is exact-match scoring; the choice-scored value of the same answers is 68.1 (`csqa_choice.json`). Those answers were usable. The re-answering here is a second valid run, and the two differ by run-to-run variation (GSM8K at 2 and 5% flips: 61.9 / 41.8 and 63.6 / 40.3 in Phase A against 61.4 / 41.6 and 63.7 / 40.1 here).
- **LoRA:** new answers for the six conditions with each of the six models (`exp/phaseC/g{1,2}_plainnz_lora_s{0,1,2}/eval_curve`), same command as their existing evals.
- 0 and 10% are the existing answers.

### Accuracy (%) and the share of noisy questions the gate sent to liblouis

The last column is the share of questions whose braille differs from the clean braille that the gate judged clean.

| Data | Gr. | Noise | Rate | Pipeline | Decoder | Gated | LoRA, 3 seeds | Noisy questions sent to liblouis |
|---|---|---|---|---|---|---|---|---|
| GSM8K | 1 | clean | 0% | 81.5 | 79.2 | 81.4 | 86.0 | none changed |
| GSM8K | 1 | flips | 2% | 61.4 | 75.5 | 75.1 | 78.5 | 4.5% (57 of 1278) |
| GSM8K | 1 | flips | 5% | 41.6 | 69.1 | 69.2 | 68.2 | 0.4% (5 of 1318) |
| GSM8K | 1 | flips | 10% | 21.2 | 59.5 | 59.5 | 51.0 | 0.0% (0 of 1318) |
| GSM8K | 1 | writing | 2% | 63.1 | 74.5 | 74.3 | 78.6 | 6.2% (78 of 1250) |
| GSM8K | 1 | writing | 5% | 45.3 | 68.4 | 68.4 | 69.1 | 0.5% (6 of 1319) |
| GSM8K | 1 | writing | 10% | 23.5 | 56.3 | 56.3 | 51.1 | 0.0% (0 of 1319) |
| GSM8K | 1 | OCR | 2% | 64.5 | 72.4 | 72.6 | 78.0 | 13.2% (168 of 1272) |
| GSM8K | 1 | OCR | 5% | 42.4 | 60.0 | 60.1 | 64.4 | 1.5% (20 of 1318) |
| GSM8K | 1 | OCR | 10% | 26.6 | 49.4 | 49.4 | 50.8 | 0.2% (2 of 1318) |
| GSM8K | 2 | clean | 0% | 80.7 | 80.0 | 80.9 | 84.0 | none changed |
| GSM8K | 2 | flips | 2% | 63.7 | 75.9 | 75.7 | 76.9 | 19.2% (235 of 1221) |
| GSM8K | 2 | flips | 5% | 40.1 | 68.4 | 68.2 | 64.1 | 2.9% (38 of 1313) |
| GSM8K | 2 | flips | 10% | 22.9 | 59.9 | 59.9 | 47.3 | 0.2% (3 of 1319) |
| GSM8K | 2 | writing | 2% | 63.3 | 75.7 | 74.6 | 75.3 | 20.7% (255 of 1232) |
| GSM8K | 2 | writing | 5% | 44.9 | 68.3 | 67.5 | 64.0 | 3.5% (46 of 1314) |
| GSM8K | 2 | writing | 10% | 23.5 | 55.4 | 55.4 | 47.3 | 0.1% (1 of 1318) |
| GSM8K | 2 | OCR | 2% | 63.7 | 71.0 | 69.1 | 75.0 | 33.5% (407 of 1215) |
| GSM8K | 2 | OCR | 5% | 47.0 | 64.1 | 63.5 | 62.3 | 7.3% (96 of 1314) |
| GSM8K | 2 | OCR | 10% | 29.0 | 50.0 | 49.9 | 48.5 | 0.8% (11 of 1319) |
| CSQA | 1 | clean | 0% | 68.1 | 68.0 | 68.1 | 74.9 | none changed |
| CSQA | 1 | flips | 2% | 59.5 | 67.6 | 66.7 | 73.2 | 8.2% (90 of 1096) |
| CSQA | 1 | flips | 5% | 47.7 | 65.5 | 65.6 | 70.5 | 1.2% (15 of 1220) |
| CSQA | 1 | flips | 10% | 36.0 | 63.6 | 63.6 | 63.5 | 0.0% (0 of 1221) |
| CSQA | 1 | writing | 2% | 60.3 | 66.5 | 66.6 | 74.0 | 11.1% (120 of 1077) |
| CSQA | 1 | writing | 5% | 49.0 | 65.7 | 65.5 | 70.7 | 1.6% (20 of 1214) |
| CSQA | 1 | writing | 10% | 38.7 | 62.2 | 62.2 | 64.5 | 0.1% (1 of 1221) |
| CSQA | 1 | OCR | 2% | 62.1 | 66.8 | 66.5 | 73.7 | 21.4% (234 of 1092) |
| CSQA | 1 | OCR | 5% | 54.5 | 63.1 | 62.7 | 71.0 | 6.1% (74 of 1215) |
| CSQA | 1 | OCR | 10% | 40.2 | 56.4 | 56.3 | 64.9 | 0.3% (4 of 1221) |
| CSQA | 2 | clean | 0% | 68.1 | 68.1 | 68.1 | 69.4 | none changed |
| CSQA | 2 | flips | 2% | 59.1 | 67.6 | 66.5 | 68.2 | 12.5% (131 of 1048) |
| CSQA | 2 | flips | 5% | 46.7 | 65.8 | 65.6 | 63.8 | 3.0% (36 of 1215) |
| CSQA | 2 | flips | 10% | 36.8 | 62.7 | 62.7 | 57.8 | 0.2% (3 of 1221) |
| CSQA | 2 | writing | 2% | 61.3 | 68.1 | 67.3 | 67.0 | 15.5% (156 of 1004) |
| CSQA | 2 | writing | 5% | 49.6 | 65.6 | 65.4 | 65.6 | 4.4% (53 of 1205) |
| CSQA | 2 | writing | 10% | 37.3 | 62.8 | 62.8 | 57.8 | 0.2% (3 of 1221) |
| CSQA | 2 | OCR | 2% | 61.2 | 67.1 | 65.6 | 68.2 | 22.0% (227 of 1032) |
| CSQA | 2 | OCR | 5% | 52.8 | 64.9 | 64.7 | 66.2 | 7.0% (85 of 1213) |
| CSQA | 2 | OCR | 10% | 42.3 | 57.2 | 56.8 | 59.5 | 1.1% (13 of 1221) |

### Paired intervals

| Data | Gr. | Noise | Rate | Gated minus pipeline | Gated minus decoder | Decoder minus pipeline | Gated minus LoRA | Decoder minus LoRA |
|---|---|---|---|---|---|---|---|---|
| GSM8K | 1 | clean | 0% | -0.1 [-0.2, 0.0] n.s. | +2.2 [1.2, 3.3] | -2.3 [-3.3, -1.3] | -4.6 [-6.5, -2.7] | -6.8 [-8.8, -4.8] |
| GSM8K | 1 | flips | 2% | +13.7 [11.1, 16.4] | -0.4 [-0.8, 0.1] n.s. | +14.1 [11.5, 16.8] | -3.4 [-5.6, -1.2] | -3.0 [-5.2, -0.8] |
| GSM8K | 1 | flips | 5% | +27.6 [24.7, 30.6] | +0.1 [0.0, 0.2] n.s. | +27.5 [24.6, 30.5] | +1.0 [-1.3, 3.4] n.s. | +0.9 [-1.4, 3.3] n.s. |
| GSM8K | 1 | flips | 10% | +38.3 [35.3, 41.2] | +0.0 [0.0, 0.0] n.s. | +38.3 [35.3, 41.2] | +8.5 [6.0, 10.9] | +8.5 [6.0, 10.9] |
| GSM8K | 1 | writing | 2% | +11.2 [8.8, 13.6] | -0.2 [-0.8, 0.4] n.s. | +11.4 [8.9, 13.9] | -4.3 [-6.4, -2.2] | -4.0 [-6.2, -1.9] |
| GSM8K | 1 | writing | 5% | +23.1 [20.2, 26.1] | +0.0 [0.0, 0.0] n.s. | +23.1 [20.2, 26.1] | -0.8 [-3.0, 1.6] n.s. | -0.8 [-3.0, 1.6] n.s. |
| GSM8K | 1 | writing | 10% | +32.8 [29.9, 35.7] | +0.0 [0.0, 0.0] n.s. | +32.8 [29.9, 35.7] | +5.2 [2.8, 7.6] | +5.2 [2.8, 7.6] |
| GSM8K | 1 | OCR | 2% | +8.1 [5.8, 10.4] | +0.2 [-0.5, 1.1] n.s. | +7.9 [5.5, 10.4] | -5.3 [-7.6, -3.2] | -5.6 [-7.8, -3.4] |
| GSM8K | 1 | OCR | 5% | +17.7 [14.9, 20.5] | +0.2 [0.0, 0.4] n.s. | +17.6 [14.8, 20.3] | -4.3 [-6.6, -2.0] | -4.5 [-6.8, -2.1] |
| GSM8K | 1 | OCR | 10% | +22.8 [20.2, 25.6] | +0.0 [0.0, 0.0] n.s. | +22.8 [20.2, 25.6] | -1.4 [-3.9, 1.1] n.s. | -1.4 [-3.9, 1.1] n.s. |
| GSM8K | 2 | clean | 0% | +0.2 [-0.4, 0.7] n.s. | +0.9 [0.0, 1.9] n.s. | -0.8 [-1.9, 0.3] n.s. | -3.1 [-5.2, -1.0] | -4.0 [-6.1, -1.9] |
| GSM8K | 2 | flips | 2% | +12.0 [9.6, 14.3] | -0.2 [-1.1, 0.7] n.s. | +12.2 [9.6, 14.8] | -1.2 [-3.4, 1.0] n.s. | -1.0 [-3.2, 1.2] n.s. |
| GSM8K | 2 | flips | 5% | +28.1 [25.2, 31.0] | -0.2 [-0.6, 0.2] n.s. | +28.3 [25.4, 31.2] | +4.1 [1.8, 6.4] | +4.2 [2.0, 6.6] |
| GSM8K | 2 | flips | 10% | +37.0 [34.0, 40.0] | +0.0 [0.0, 0.0] n.s. | +37.0 [34.0, 40.0] | +12.6 [10.1, 15.1] | +12.6 [10.1, 15.1] |
| GSM8K | 2 | writing | 2% | +11.3 [9.0, 13.6] | -1.1 [-2.0, -0.1] | +12.4 [9.9, 14.8] | -0.7 [-2.9, 1.6] n.s. | +0.4 [-1.8, 2.6] n.s. |
| GSM8K | 2 | writing | 5% | +22.6 [19.8, 25.5] | -0.8 [-1.4, -0.4] | +23.4 [20.6, 26.3] | +3.4 [1.2, 5.7] | +4.3 [2.0, 6.5] |
| GSM8K | 2 | writing | 10% | +31.9 [29.1, 34.7] | +0.0 [0.0, 0.0] n.s. | +31.9 [29.1, 34.7] | +8.1 [5.7, 10.6] | +8.1 [5.7, 10.6] |
| GSM8K | 2 | OCR | 2% | +5.4 [3.5, 7.3] | -1.9 [-3.2, -0.6] | +7.3 [5.0, 9.6] | -5.9 [-8.1, -3.7] | -4.0 [-6.2, -1.8] |
| GSM8K | 2 | OCR | 5% | +16.5 [14.0, 19.1] | -0.5 [-1.2, 0.2] n.s. | +17.1 [14.4, 19.8] | +1.3 [-1.2, 3.7] n.s. | +1.8 [-0.7, 4.3] n.s. |
| GSM8K | 2 | OCR | 10% | +20.9 [18.1, 23.7] | -0.2 [-0.5, 0.2] n.s. | +21.1 [18.3, 23.9] | +1.4 [-1.0, 3.7] n.s. | +1.5 [-0.8, 3.9] n.s. |
| CSQA | 1 | clean | 0% | +0.0 [0.0, 0.0] n.s. | +0.1 [-0.4, 0.6] n.s. | -0.1 [-0.6, 0.4] n.s. | -6.9 [-9.2, -4.5] | -6.9 [-9.3, -4.6] |
| CSQA | 1 | flips | 2% | +7.1 [4.8, 9.4] | -0.9 [-1.6, -0.2] | +8.0 [5.7, 10.5] | -6.6 [-9.0, -4.1] | -5.7 [-8.1, -3.2] |
| CSQA | 1 | flips | 5% | +17.9 [15.0, 21.0] | +0.1 [-0.2, 0.5] n.s. | +17.9 [14.8, 21.0] | -4.9 [-7.5, -2.3] | -4.9 [-7.5, -2.3] |
| CSQA | 1 | flips | 10% | +27.5 [24.1, 30.9] | +0.0 [0.0, 0.0] n.s. | +27.5 [24.1, 30.9] | +0.0 [-2.9, 2.9] n.s. | +0.0 [-2.9, 2.9] n.s. |
| CSQA | 1 | writing | 2% | +6.3 [4.2, 8.4] | +0.1 [-0.6, 0.8] n.s. | +6.2 [4.0, 8.4] | -7.4 [-9.8, -5.0] | -7.5 [-9.9, -5.1] |
| CSQA | 1 | writing | 5% | +16.5 [13.5, 19.6] | -0.2 [-0.5, 0.2] n.s. | +16.7 [13.6, 19.8] | -5.2 [-7.8, -2.7] | -5.1 [-7.6, -2.5] |
| CSQA | 1 | writing | 10% | +23.4 [20.1, 26.8] | +0.0 [0.0, 0.0] n.s. | +23.4 [20.1, 26.8] | -2.4 [-5.1, 0.4] n.s. | -2.4 [-5.1, 0.4] n.s. |
| CSQA | 1 | OCR | 2% | +4.4 [2.4, 6.6] | -0.3 [-1.2, 0.6] n.s. | +4.8 [2.5, 7.0] | -7.2 [-9.6, -4.8] | -6.9 [-9.3, -4.5] |
| CSQA | 1 | OCR | 5% | +8.2 [5.5, 10.9] | -0.5 [-1.1, 0.0] n.s. | +8.7 [5.9, 11.4] | -8.4 [-11.0, -5.7] | -7.9 [-10.5, -5.3] |
| CSQA | 1 | OCR | 10% | +16.1 [12.9, 19.3] | -0.1 [-0.2, 0.0] n.s. | +16.2 [13.0, 19.5] | -8.6 [-11.5, -5.8] | -8.5 [-11.4, -5.7] |
| CSQA | 2 | clean | 0% | +0.0 [-0.2, 0.2] n.s. | +0.0 [-0.5, 0.5] n.s. | +0.0 [-0.6, 0.6] n.s. | -1.4 [-3.9, 1.2] n.s. | -1.4 [-3.8, 1.2] n.s. |
| CSQA | 2 | flips | 2% | +7.4 [5.0, 9.7] | -1.1 [-1.8, -0.4] | +8.4 [6.0, 11.0] | -1.7 [-4.2, 0.9] n.s. | -0.6 [-3.1, 1.9] n.s. |
| CSQA | 2 | flips | 5% | +18.9 [15.8, 22.0] | -0.2 [-0.5, 0.2] n.s. | +19.1 [16.0, 22.2] | +1.8 [-1.0, 4.4] n.s. | +1.9 [-0.8, 4.6] n.s. |
| CSQA | 2 | flips | 10% | +25.9 [22.4, 29.3] | -0.1 [-0.2, 0.0] n.s. | +26.0 [22.5, 29.4] | +4.9 [2.0, 7.8] | +5.0 [2.0, 7.9] |
| CSQA | 2 | writing | 2% | +6.1 [4.0, 8.2] | -0.7 [-1.5, -0.1] | +6.8 [4.7, 9.0] | +0.4 [-2.2, 2.9] n.s. | +1.1 [-1.5, 3.7] n.s. |
| CSQA | 2 | writing | 5% | +15.8 [12.9, 18.8] | -0.2 [-0.7, 0.3] n.s. | +16.0 [12.9, 18.9] | -0.2 [-2.9, 2.6] n.s. | -0.0 [-2.7, 2.8] n.s. |
| CSQA | 2 | writing | 10% | +25.5 [22.1, 28.8] | +0.0 [-0.2, 0.2] n.s. | +25.5 [22.0, 28.8] | +5.0 [2.1, 7.8] | +5.0 [2.1, 7.8] |
| CSQA | 2 | OCR | 2% | +4.4 [2.5, 6.5] | -1.5 [-2.5, -0.6] | +5.9 [3.7, 8.1] | -2.6 [-5.2, 0.1] n.s. | -1.1 [-3.7, 1.6] n.s. |
| CSQA | 2 | OCR | 5% | +11.9 [9.2, 14.6] | -0.2 [-1.0, 0.5] n.s. | +12.1 [9.3, 14.9] | -1.5 [-4.3, 1.3] n.s. | -1.3 [-4.0, 1.5] n.s. |
| CSQA | 2 | OCR | 10% | +14.5 [11.3, 17.6] | -0.5 [-0.9, -0.2] | +15.0 [11.8, 18.2] | -2.7 [-5.7, 0.2] n.s. | -2.2 [-5.1, 0.7] n.s. |

### The noisy questions the gate sent to liblouis

Accuracy of the two systems on exactly those questions, 2 and 5%.

| Data | Gr. | Noise | Rate | Questions | Pipeline | Decoder |
|---|---|---|---|---|---|---|
| GSM8K | 1 | flips | 2% | 57 | 68.4 | 78.9 |
| GSM8K | 1 | flips | 5% | 5 | 60.0 | 40.0 |
| GSM8K | 1 | writing | 2% | 78 | 71.8 | 75.6 |
| GSM8K | 1 | writing | 5% | 6 | 50.0 | 50.0 |
| GSM8K | 1 | OCR | 2% | 168 | 75.0 | 74.4 |
| GSM8K | 1 | OCR | 5% | 20 | 65.0 | 55.0 |
| GSM8K | 2 | flips | 2% | 235 | 76.2 | 77.4 |
| GSM8K | 2 | flips | 5% | 38 | 55.3 | 60.5 |
| GSM8K | 2 | writing | 2% | 255 | 69.4 | 74.9 |
| GSM8K | 2 | writing | 5% | 46 | 58.7 | 82.6 |
| GSM8K | 2 | OCR | 2% | 407 | 65.4 | 72.0 |
| GSM8K | 2 | OCR | 5% | 96 | 65.6 | 72.9 |
| CSQA | 1 | flips | 2% | 90 | 57.8 | 70.0 |
| CSQA | 1 | flips | 5% | 15 | 60.0 | 53.3 |
| CSQA | 1 | writing | 2% | 120 | 58.3 | 58.3 |
| CSQA | 1 | writing | 5% | 20 | 60.0 | 70.0 |
| CSQA | 1 | OCR | 2% | 234 | 61.5 | 62.8 |
| CSQA | 1 | OCR | 5% | 74 | 55.4 | 63.5 |
| CSQA | 2 | flips | 2% | 131 | 61.8 | 73.3 |
| CSQA | 2 | flips | 5% | 36 | 58.3 | 63.9 |
| CSQA | 2 | writing | 2% | 156 | 60.3 | 65.4 |
| CSQA | 2 | writing | 5% | 53 | 52.8 | 56.6 |
| CSQA | 2 | OCR | 2% | 227 | 59.0 | 67.4 |
| CSQA | 2 | OCR | 5% | 85 | 58.8 | 62.4 |

### Dev-only analysis: other thresholds (not the reported system)

The reported test system is unchanged. This table uses only the 10,000 dev questions per grade: for other operating points of the detector, the share of clean dev questions sent to the decoder against the share of noisy dev questions sent to liblouis. No dev answers exist, so this is detection only.

Grade 1:

| Rule | Clean dev questions sent to the decoder % | Missed at 2% | Missed at 5% | Missed at 10% | Missed at 2%, flips / writing / OCR |
|---|---|---|---|---|---|
| as fit (reported system) | 2.2 | 8.9 | 1.6 | 0.1 | 5.1 / 6.7 / 14.8 |
| any reader/liblouis disagreement (dis > 0) | 2.5 | 8.7 | 1.6 | 0.1 | 4.9 / 6.6 / 14.7 |
| any disagreement or round-trip mismatch (dis > 0 or rt > 0) | 2.5 | 8.6 | 1.5 | 0.1 | 4.9 / 6.6 / 14.3 |
| logistic score > -1.347 (clean false alarms about 5%) | 5.0 | 8.5 | 1.1 | 0.1 | 4.9 / 6.8 / 14.0 |
| logistic score > -1.423 (clean false alarms about 10%) | 10.0 | 6.8 | 0.7 | 0.0 | 3.8 / 5.4 / 11.4 |
| logistic score > -1.478 (clean false alarms about 20%) | 20.0 | 5.5 | 0.5 | 0.0 | 3.0 / 4.1 / 9.6 |
| logistic score > -1.525 (clean false alarms about 30%) | 30.0 | 4.4 | 0.4 | 0.0 | 2.2 / 3.3 / 7.6 |
| logistic score > -1.675 (clean false alarms about 50%) | 50.0 | 3.4 | 0.4 | 0.0 | 1.4 / 2.8 / 6.0 |

Grade 2:

| Rule | Clean dev questions sent to the decoder % | Missed at 2% | Missed at 5% | Missed at 10% | Missed at 2%, flips / writing / OCR |
|---|---|---|---|---|---|
| as fit (reported system) | 9.9 | 20.0 | 4.7 | 0.4 | 16.5 / 16.5 / 27.2 |
| any reader/liblouis disagreement (dis > 0) | 14.5 | 15.7 | 4.3 | 0.5 | 12.0 / 11.8 / 23.4 |
| any disagreement or round-trip mismatch (dis > 0 or rt > 0) | 14.5 | 14.1 | 3.9 | 0.4 | 11.2 / 10.0 / 21.2 |
| logistic score > -0.319 (clean false alarms about 5%) | 5.0 | 32.8 | 8.6 | 0.8 | 29.4 / 28.3 / 40.6 |
| logistic score > -0.885 (clean false alarms about 10%) | 10.0 | 20.0 | 4.6 | 0.4 | 16.5 / 16.5 / 27.2 |
| logistic score > -1.454 (clean false alarms about 20%) | 20.0 | 11.7 | 2.9 | 0.2 | 9.4 / 8.2 / 17.7 |
| logistic score > -1.487 (clean false alarms about 30%) | 30.0 | 9.7 | 2.6 | 0.2 | 7.2 / 6.8 / 15.2 |
| logistic score > -1.537 (clean false alarms about 50%) | 50.0 | 7.2 | 1.8 | 0.2 | 5.3 / 5.0 / 11.5 |

- **Grade 2:** judging a question noisy on any reader/liblouis disagreement or round-trip mismatch would send 14.5% of clean dev questions to the decoder in place of 9.9% and cut the misses at 2% from 20.0% to 14.1%. Halving them takes about 30% of clean questions. Since the Grade 2 decoder costs only 0.8 points on clean GSM8K, a looser Grade 2 gate gives up little on clean input.
- **Grade 1:** the fitted threshold already fires on almost any disagreement. No threshold on these signals gets the 2% misses much below 8.5% without sending 10% or more of clean questions to the decoder, where the Grade 1 decoder costs 2.3 points.
- The missed questions are those where the reader's top reading agrees with liblouis on every word and the round trip reproduces the input. One or two corrupted cells that still read as a valid word leave no trace in these signals.

### Not as planned

- One decode job (628649, Grade 1 OCR 5%) landed on the same slow node as the earlier outlier (g004) and took 2.0 hours against about 1.1 for its siblings; its outputs are complete.
- Eleven of twelve decode jobs show FAILED in Slurm from the vLLM teardown abort; all 24 decoded files, 24 decoder answer files, 16 pipeline answer files and 72 LoRA answer files are full length.

### Reproduce

```
python scripts/nc_curve_inputs.py --bb $BRL_SCRATCH/ext/braillebench --out data/curve_inputs
bash scripts/nc_curve_submit.sh decode       # jobs 628644 to 628655
bash scripts/nc_curve_submit.sh baselines    # pipeline 628656, LoRA 628657 to 628662
bash scripts/nc_curve_submit.sh answer       # 628749, 628750, 628762
python scripts/nc_curve_ci.py --out exp/nc/ablation/curve.json > exp/nc/ablation/curve_tables.md
```

Runs: `exp/nc/g{1,2}/inputs_curve` (decodes, `decode_meta_e_*.json`), `exp/nc/g{1,2}/qa_curve_8k`, `exp/nc/curve/pipe_8k`, `exp/phaseC/g{1,2}_plainnz_lora_s{0,1,2}/eval_curve`; intervals and gate routing in `exp/nc/ablation/curve.json`. Code commits 2ee9376 (inputs, submit) and 0787867 (intervals); each result file records its command, commit and job. liblouis 3.32.0.

GPU time for this section: 18.2 hours (decoding 13.9, LoRA answering 3.9, pipeline answering 0.2, decoder answering 0.2). Both sections together: 31.8 hours.

## Reading versus answering (added 2026-12-14)

**Results.**

1. **The LoRA's lead at 0% and 2% noise is an answering gain, not a reading gain.** On the original print questions the fine-tuned models answer 3.5 to 7.5 points better than the stock model (GSM8K 89.0 and 86.5 against 83.0; CommonsenseQA 75.0 and 75.8 against 68.3).
2. **With the answerer held fixed, the decoder is never the worse reader.** When the same LoRA answers, decoder output beats the LoRA's own reading of braille in 32 of 40 cells and is level in 8; it is behind in none. Ahead / level / behind by noise rate: 1 / 3 / 0 clean, 7 / 5 / 0 at 2%, 12 / 0 / 0 at 5%, 12 / 0 / 0 at 10%. The lead is 1.7 to 10.4 points at 5% and 3.2 to 16.5 at 10%.
3. **Decoder then LoRA is the best system measured, at every rate.** It is 2.9 to 11.7 points above decoder then stock in all 40 cells (every interval excludes zero), about the size of the print gain on GSM8K and larger than it on CommonsenseQA under noise (up to +11.7 at 10% OCR).
4. **Grade 2 CommonsenseQA shows the LoRA misreading clean braille.** Reading clean Grade 2 braille it scores 69.4, 6.4 points below its own print score; through the decoder it scores 75.7, level with print.

Setting: the noise-trained plain LoRA of the matching grade, three seeds, per-item mean over seeds; Qwen3-1.7B base, 8192 tokens, thinking off, the same prompts, extraction and answering command as everywhere else; reader seed 0; gate as fit, not refit. Paired bootstrap, 10,000 resamples, seed 0. Print reading by the LoRA models is not degenerate (88.2 to 89.5 on GSM8K print in five of six models), so no arm was stopped.

### What was run and what was reused

- **Reused:** LoRA and stock answers on the original print questions (`exp/phaseC/*/eval/*_print_details.jsonl`, `exp/v2llm/print_pipe`), LoRA answers from braille at all rates (`eval`, `eval_curve`), stock answers on decoder output and pipeline output.
- **New:** each of the six LoRA models answering the decoder's print output at clean and 10% (`exp/nc/g{1,2}/inputs_qwen`, `pipe_ncjoint`) and at 2% and 5% (`inputs_curve`, `pipe_nce`).
- **New, gated arm:** the gated system's input is the decoder's reading where the gate judges noisy and liblouis output elsewhere. The LoRA answered the liblouis records of exactly the questions judged clean (`scripts/nc_rva_inputs.py`, one file per grade and dataset with a position-aligned `print.jsonl`), and those answers are combined per item with its answers on decoder output. This is how the stock gated numbers were computed.

### (i) Answering gain on print

| Data | LoRA grade | Stock on print | LoRA on print, seeds 0 / 1 / 2 | LoRA mean | LoRA minus stock |
|---|---|---|---|---|---|
| GSM8K | 1 | 83.0 | 88.7 / 88.9 / 89.5 | 89.0 | +6.0 [4.2, 7.9] |
| GSM8K | 2 | 83.0 | 89.4 / 81.9 / 88.2 | 86.5 | +3.5 [1.5, 5.4] |
| CSQA | 1 | 68.3 | 74.8 / 74.7 / 75.6 | 75.0 | +6.7 [4.5, 9.1] |
| CSQA | 2 | 68.3 | 76.2 / 74.7 / 76.6 | 75.8 | +7.5 [5.2, 9.8] |

Grade 2 seed 1 is an outlier on GSM8K print (81.9 against 89.4 and 88.2); its braille-reading score is in line with the other seeds (83.6).

### Accuracy (%)

| Data | Gr. | Noise | Rate | LoRA reads braille | Decoder then LoRA | Gated then LoRA | Decoder then stock | Gated then stock | LoRA on print |
|---|---|---|---|---|---|---|---|---|---|
| GSM8K | 1 | clean | 0% | 86.0 | 86.4 | 88.7 | 79.2 | 81.4 | 89.0 |
| GSM8K | 1 | flips | 2% | 78.5 | 82.4 | 82.2 | 75.5 | 75.1 | 89.0 |
| GSM8K | 1 | flips | 5% | 68.2 | 76.4 | 76.4 | 69.1 | 69.2 | 89.0 |
| GSM8K | 1 | flips | 10% | 51.0 | 65.7 | 65.7 | 59.5 | 59.5 | 89.0 |
| GSM8K | 1 | writing | 2% | 78.6 | 80.6 | 80.6 | 74.5 | 74.3 | 89.0 |
| GSM8K | 1 | writing | 5% | 69.1 | 75.5 | 75.5 | 68.4 | 68.4 | 89.0 |
| GSM8K | 1 | writing | 10% | 51.1 | 63.4 | 63.4 | 56.3 | 56.3 | 89.0 |
| GSM8K | 1 | OCR | 2% | 78.0 | 79.1 | 79.4 | 72.4 | 72.6 | 89.0 |
| GSM8K | 1 | OCR | 5% | 64.4 | 67.6 | 67.7 | 60.0 | 60.1 | 89.0 |
| GSM8K | 1 | OCR | 10% | 50.8 | 55.8 | 55.8 | 49.4 | 49.4 | 89.0 |
| GSM8K | 2 | clean | 0% | 84.0 | 83.1 | 84.8 | 80.0 | 80.9 | 86.5 |
| GSM8K | 2 | flips | 2% | 76.9 | 79.6 | 79.3 | 75.9 | 75.7 | 86.5 |
| GSM8K | 2 | flips | 5% | 64.1 | 72.2 | 72.0 | 68.4 | 68.2 | 86.5 |
| GSM8K | 2 | flips | 10% | 47.3 | 63.8 | 63.8 | 59.9 | 59.9 | 86.5 |
| GSM8K | 2 | writing | 2% | 75.3 | 78.5 | 77.5 | 75.7 | 74.6 | 86.5 |
| GSM8K | 2 | writing | 5% | 64.0 | 71.8 | 71.6 | 68.3 | 67.5 | 86.5 |
| GSM8K | 2 | writing | 10% | 47.3 | 59.8 | 59.8 | 55.4 | 55.4 | 86.5 |
| GSM8K | 2 | OCR | 2% | 75.0 | 75.5 | 74.5 | 71.0 | 69.1 | 86.5 |
| GSM8K | 2 | OCR | 5% | 62.3 | 67.3 | 66.8 | 64.1 | 63.5 | 86.5 |
| GSM8K | 2 | OCR | 10% | 48.5 | 53.3 | 53.3 | 50.0 | 49.9 | 86.5 |
| CSQA | 1 | clean | 0% | 74.9 | 74.7 | 75.0 | 68.0 | 68.1 | 75.0 |
| CSQA | 1 | flips | 2% | 73.2 | 74.6 | 74.4 | 67.6 | 66.7 | 75.0 |
| CSQA | 1 | flips | 5% | 70.5 | 74.3 | 74.4 | 65.5 | 65.6 | 75.0 |
| CSQA | 1 | flips | 10% | 63.5 | 72.8 | 72.8 | 63.6 | 63.6 | 75.0 |
| CSQA | 1 | writing | 2% | 74.0 | 74.1 | 74.1 | 66.5 | 66.6 | 75.0 |
| CSQA | 1 | writing | 5% | 70.7 | 73.5 | 73.4 | 65.7 | 65.5 | 75.0 |
| CSQA | 1 | writing | 10% | 64.5 | 70.9 | 70.9 | 62.2 | 62.2 | 75.0 |
| CSQA | 1 | OCR | 2% | 73.7 | 73.7 | 73.8 | 66.8 | 66.5 | 75.0 |
| CSQA | 1 | OCR | 5% | 71.0 | 72.7 | 72.6 | 63.1 | 62.7 | 75.0 |
| CSQA | 1 | OCR | 10% | 64.9 | 68.2 | 68.1 | 56.4 | 56.3 | 75.0 |
| CSQA | 2 | clean | 0% | 69.4 | 75.7 | 76.0 | 68.1 | 68.1 | 75.8 |
| CSQA | 2 | flips | 2% | 68.2 | 74.9 | 74.4 | 67.6 | 66.5 | 75.8 |
| CSQA | 2 | flips | 5% | 63.8 | 74.3 | 74.1 | 65.8 | 65.6 | 75.8 |
| CSQA | 2 | flips | 10% | 57.8 | 71.9 | 71.8 | 62.7 | 62.7 | 75.8 |
| CSQA | 2 | writing | 2% | 67.0 | 75.1 | 74.5 | 68.1 | 67.3 | 75.8 |
| CSQA | 2 | writing | 5% | 65.6 | 74.4 | 74.3 | 65.6 | 65.4 | 75.8 |
| CSQA | 2 | writing | 10% | 57.8 | 72.6 | 72.6 | 62.8 | 62.8 | 75.8 |
| CSQA | 2 | OCR | 2% | 68.2 | 74.9 | 74.3 | 67.1 | 65.6 | 75.8 |
| CSQA | 2 | OCR | 5% | 66.2 | 73.8 | 73.7 | 64.9 | 64.7 | 75.8 |
| CSQA | 2 | OCR | 10% | 59.5 | 68.0 | 67.7 | 57.2 | 56.8 | 75.8 |

### (ii) and (iii): paired intervals

| Data | Gr. | Noise | Rate | Decoder then LoRA minus LoRA reading braille | Gated then LoRA minus LoRA reading braille | Decoder then LoRA minus decoder then stock | Gated then LoRA minus gated then stock |
|---|---|---|---|---|---|---|---|
| GSM8K | 1 | clean | 0% | +0.4 [-0.9, 1.6] n.s. | +2.7 [1.6, 3.8] | +7.2 [5.3, 9.0] | +7.3 [5.5, 9.1] |
| GSM8K | 1 | flips | 2% | +3.9 [2.3, 5.5] | +3.7 [2.1, 5.2] | +6.9 [5.1, 8.7] | +7.1 [5.2, 8.9] |
| GSM8K | 1 | flips | 5% | +8.2 [6.5, 10.0] | +8.2 [6.5, 10.0] | +7.3 [5.5, 9.1] | +7.2 [5.4, 9.0] |
| GSM8K | 1 | flips | 10% | +14.7 [12.6, 16.7] | +14.7 [12.6, 16.7] | +6.2 [4.4, 8.0] | +6.2 [4.4, 8.0] |
| GSM8K | 1 | writing | 2% | +2.0 [0.4, 3.6] | +2.0 [0.4, 3.6] | +6.1 [4.4, 7.8] | +6.3 [4.5, 8.0] |
| GSM8K | 1 | writing | 5% | +6.4 [4.6, 8.1] | +6.4 [4.6, 8.1] | +7.1 [5.3, 9.0] | +7.1 [5.3, 9.0] |
| GSM8K | 1 | writing | 10% | +12.2 [10.1, 14.3] | +12.2 [10.1, 14.3] | +7.0 [5.3, 8.7] | +7.0 [5.3, 8.7] |
| GSM8K | 1 | OCR | 2% | +1.2 [-0.5, 2.8] n.s. | +1.4 [-0.2, 3.0] n.s. | +6.7 [5.0, 8.5] | +6.7 [5.0, 8.5] |
| GSM8K | 1 | OCR | 5% | +3.2 [1.4, 5.0] | +3.2 [1.4, 5.0] | +7.7 [5.8, 9.5] | +7.5 [5.7, 9.4] |
| GSM8K | 1 | OCR | 10% | +5.0 [2.9, 7.1] | +5.0 [2.9, 7.1] | +6.4 [4.5, 8.2] | +6.4 [4.5, 8.2] |
| GSM8K | 2 | clean | 0% | -0.9 [-2.4, 0.6] n.s. | +0.8 [-0.6, 2.1] n.s. | +3.1 [1.2, 5.1] | +3.9 [1.9, 5.9] |
| GSM8K | 2 | flips | 2% | +2.7 [1.1, 4.3] | +2.4 [0.8, 4.0] | +3.7 [1.8, 5.6] | +3.6 [1.7, 5.5] |
| GSM8K | 2 | flips | 5% | +8.1 [6.1, 10.0] | +7.9 [5.9, 9.8] | +3.8 [2.0, 5.7] | +3.8 [1.9, 5.6] |
| GSM8K | 2 | flips | 10% | +16.5 [14.4, 18.7] | +16.5 [14.4, 18.7] | +3.9 [2.1, 5.8] | +3.9 [2.1, 5.8] |
| GSM8K | 2 | writing | 2% | +3.2 [1.6, 4.9] | +2.2 [0.6, 4.0] | +2.9 [1.0, 4.7] | +2.9 [1.0, 4.8] |
| GSM8K | 2 | writing | 5% | +7.8 [5.8, 9.7] | +7.6 [5.7, 9.5] | +3.5 [1.6, 5.3] | +4.1 [2.2, 6.0] |
| GSM8K | 2 | writing | 10% | +12.5 [10.3, 14.6] | +12.5 [10.3, 14.6] | +4.4 [2.6, 6.2] | +4.4 [2.6, 6.2] |
| GSM8K | 2 | OCR | 2% | +0.6 [-1.2, 2.3] n.s. | -0.4 [-2.1, 1.3] n.s. | +4.5 [2.7, 6.5] | +5.5 [3.5, 7.5] |
| GSM8K | 2 | OCR | 5% | +5.0 [3.0, 7.1] | +4.6 [2.5, 6.6] | +3.2 [1.4, 5.0] | +3.3 [1.5, 5.2] |
| GSM8K | 2 | OCR | 10% | +4.8 [2.8, 6.8] | +4.8 [2.8, 6.8] | +3.3 [1.4, 5.2] | +3.4 [1.6, 5.4] |
| CSQA | 1 | clean | 0% | -0.2 [-1.3, 1.0] n.s. | +0.1 [-1.0, 1.1] n.s. | +6.8 [4.5, 9.1] | +6.9 [4.6, 9.2] |
| CSQA | 1 | flips | 2% | +1.4 [-0.0, 2.8] n.s. | +1.2 [-0.2, 2.6] n.s. | +7.0 [4.8, 9.4] | +7.8 [5.5, 10.1] |
| CSQA | 1 | flips | 5% | +3.8 [2.2, 5.5] | +4.0 [2.3, 5.6] | +8.8 [6.4, 11.2] | +8.8 [6.5, 11.2] |
| CSQA | 1 | flips | 10% | +9.3 [7.3, 11.3] | +9.3 [7.3, 11.3] | +9.3 [6.8, 11.7] | +9.3 [6.8, 11.7] |
| CSQA | 1 | writing | 2% | +0.1 [-1.4, 1.4] n.s. | +0.1 [-1.3, 1.6] n.s. | +7.6 [5.2, 9.9] | +7.6 [5.2, 9.9] |
| CSQA | 1 | writing | 5% | +2.8 [1.2, 4.3] | +2.7 [1.1, 4.2] | +7.8 [5.6, 10.2] | +7.9 [5.6, 10.3] |
| CSQA | 1 | writing | 10% | +6.4 [4.3, 8.4] | +6.4 [4.3, 8.4] | +8.8 [6.4, 11.2] | +8.8 [6.4, 11.2] |
| CSQA | 1 | OCR | 2% | -0.0 [-1.4, 1.4] n.s. | +0.1 [-1.3, 1.5] n.s. | +6.9 [4.6, 9.1] | +7.3 [5.0, 9.6] |
| CSQA | 1 | OCR | 5% | +1.7 [0.1, 3.4] | +1.6 [0.0, 3.2] | +9.6 [7.2, 11.9] | +10.0 [7.6, 12.3] |
| CSQA | 1 | OCR | 10% | +3.2 [1.2, 5.2] | +3.2 [1.2, 5.2] | +11.7 [9.3, 14.2] | +11.8 [9.3, 14.3] |
| CSQA | 2 | clean | 0% | +6.3 [4.8, 7.9] | +6.6 [5.0, 8.2] | +7.7 [5.4, 9.9] | +7.9 [5.7, 10.2] |
| CSQA | 2 | flips | 2% | +6.7 [5.1, 8.4] | +6.2 [4.6, 7.9] | +7.3 [5.1, 9.6] | +7.9 [5.6, 10.2] |
| CSQA | 2 | flips | 5% | +10.4 [8.5, 12.3] | +10.2 [8.4, 12.2] | +8.5 [6.2, 10.8] | +8.5 [6.2, 10.8] |
| CSQA | 2 | flips | 10% | +14.1 [12.1, 16.2] | +14.0 [12.0, 16.1] | +9.2 [6.8, 11.6] | +9.1 [6.7, 11.6] |
| CSQA | 2 | writing | 2% | +8.1 [6.3, 9.9] | +7.5 [5.7, 9.3] | +7.0 [4.8, 9.3] | +7.2 [4.9, 9.4] |
| CSQA | 2 | writing | 5% | +8.8 [6.9, 10.8] | +8.7 [6.8, 10.6] | +8.8 [6.6, 11.2] | +8.9 [6.6, 11.2] |
| CSQA | 2 | writing | 10% | +14.8 [12.6, 17.0] | +14.8 [12.7, 17.0] | +9.8 [7.4, 12.2] | +9.8 [7.5, 12.3] |
| CSQA | 2 | OCR | 2% | +6.7 [4.9, 8.5] | +6.1 [4.3, 7.9] | +7.8 [5.5, 10.1] | +8.7 [6.4, 10.9] |
| CSQA | 2 | OCR | 5% | +7.6 [5.7, 9.6] | +7.5 [5.6, 9.5] | +8.8 [6.5, 11.2] | +9.0 [6.7, 11.4] |
| CSQA | 2 | OCR | 10% | +8.5 [6.3, 10.6] | +8.2 [6.0, 10.4] | +10.7 [8.2, 13.2] | +11.0 [8.4, 13.5] |

### (ii) by noise rate: decoder (or gated system) then LoRA against the LoRA reading braille

| Rate | Cells | Decoder then LoRA: ahead / level / behind | Gated then LoRA: ahead / level / behind |
|---|---|---|---|
| 0% | 4 | 1 / 3 / 0 | 2 / 2 / 0 |
| 2% | 12 | 7 / 5 / 0 | 7 / 5 / 0 |
| 5% | 12 | 12 / 0 / 0 | 12 / 0 / 0 |
| 10% | 12 | 12 / 0 / 0 | 12 / 0 / 0 |

The five level cells at 2% are the two GSM8K OCR cells and the three Grade 1 CommonsenseQA cells. With the LoRA answering, the gate keeps its Grade 1 clean gain (gated minus decoder +2.3 [1.4, 3.3] on clean GSM8K; Grade 2 +1.6 [0.8, 2.5]) and its Grade 2 loss at 2% (GSM8K writing and OCR -1.0 [-1.7, -0.3] and -1.0 [-1.9, -0.1]).

### Reading loss against the same answerer on print

How far each reader falls below the LoRA answering the original print question.

| Data | Gr. | Noise | Rate | Decoder then LoRA minus LoRA on print | LoRA reading braille minus LoRA on print |
|---|---|---|---|---|---|
| GSM8K | 1 | clean | 0% | -2.7 [-3.8, -1.6] | -3.0 [-4.1, -1.9] |
| GSM8K | 1 | flips | 2% | -6.6 [-8.1, -5.2] | -10.5 [-12.2, -8.8] |
| GSM8K | 1 | flips | 5% | -12.6 [-14.5, -10.8] | -20.8 [-23.0, -18.8] |
| GSM8K | 1 | flips | 10% | -23.3 [-25.7, -21.0] | -38.0 [-40.4, -35.6] |
| GSM8K | 1 | writing | 2% | -8.4 [-10.1, -6.8] | -10.5 [-12.2, -8.8] |
| GSM8K | 1 | writing | 5% | -13.5 [-15.5, -11.6] | -19.9 [-21.9, -17.8] |
| GSM8K | 1 | writing | 10% | -25.7 [-28.1, -23.3] | -37.9 [-40.4, -35.4] |
| GSM8K | 1 | OCR | 2% | -9.9 [-11.6, -8.2] | -11.1 [-12.8, -9.4] |
| GSM8K | 1 | OCR | 5% | -21.4 [-23.7, -19.2] | -24.6 [-26.9, -22.3] |
| GSM8K | 1 | OCR | 10% | -33.2 [-35.8, -30.8] | -38.2 [-40.7, -35.8] |
| GSM8K | 2 | clean | 0% | -3.4 [-4.4, -2.4] | -2.5 [-3.9, -1.1] |
| GSM8K | 2 | flips | 2% | -6.9 [-8.3, -5.5] | -9.6 [-11.4, -7.8] |
| GSM8K | 2 | flips | 5% | -14.3 [-16.2, -12.4] | -22.3 [-24.6, -20.2] |
| GSM8K | 2 | flips | 10% | -22.7 [-24.9, -20.5] | -39.2 [-41.6, -36.8] |
| GSM8K | 2 | writing | 2% | -8.0 [-9.5, -6.5] | -11.2 [-13.1, -9.4] |
| GSM8K | 2 | writing | 5% | -14.7 [-16.6, -12.8] | -22.4 [-24.7, -20.2] |
| GSM8K | 2 | writing | 10% | -26.7 [-29.1, -24.3] | -39.1 [-41.7, -36.6] |
| GSM8K | 2 | OCR | 2% | -11.0 [-12.8, -9.3] | -11.5 [-13.5, -9.6] |
| GSM8K | 2 | OCR | 5% | -19.2 [-21.3, -17.1] | -24.2 [-26.6, -21.9] |
| GSM8K | 2 | OCR | 10% | -33.2 [-35.6, -30.7] | -38.0 [-40.5, -35.6] |
| CSQA | 1 | clean | 0% | -0.3 [-1.0, 0.4] n.s. | -0.1 [-1.2, 1.0] n.s. |
| CSQA | 1 | flips | 2% | -0.4 [-1.1, 0.3] n.s. | -1.8 [-3.2, -0.4] |
| CSQA | 1 | flips | 5% | -0.7 [-1.6, 0.2] n.s. | -4.6 [-6.2, -2.9] |
| CSQA | 1 | flips | 10% | -2.2 [-3.4, -1.0] | -11.5 [-13.5, -9.5] |
| CSQA | 1 | writing | 2% | -1.0 [-1.9, -0.1] | -1.0 [-2.4, 0.4] n.s. |
| CSQA | 1 | writing | 5% | -1.5 [-2.5, -0.5] | -4.3 [-5.9, -2.7] |
| CSQA | 1 | writing | 10% | -4.1 [-5.5, -2.8] | -10.5 [-12.6, -8.4] |
| CSQA | 1 | OCR | 2% | -1.3 [-2.3, -0.4] | -1.3 [-2.8, 0.1] n.s. |
| CSQA | 1 | OCR | 5% | -2.3 [-3.5, -1.0] | -4.0 [-5.7, -2.4] |
| CSQA | 1 | OCR | 10% | -6.9 [-8.7, -5.0] | -10.1 [-12.1, -8.1] |
| CSQA | 2 | clean | 0% | -0.1 [-0.8, 0.6] n.s. | -6.4 [-8.1, -4.9] |
| CSQA | 2 | flips | 2% | -1.0 [-1.7, -0.2] | -7.7 [-9.3, -6.0] |
| CSQA | 2 | flips | 5% | -1.6 [-2.6, -0.6] | -12.0 [-14.0, -10.1] |
| CSQA | 2 | flips | 10% | -3.9 [-5.3, -2.6] | -18.1 [-20.2, -16.0] |
| CSQA | 2 | writing | 2% | -0.8 [-1.6, 0.1] n.s. | -8.9 [-10.7, -7.0] |
| CSQA | 2 | writing | 5% | -1.4 [-2.6, -0.2] | -10.2 [-12.1, -8.3] |
| CSQA | 2 | writing | 10% | -3.2 [-4.5, -1.9] | -18.0 [-20.2, -15.8] |
| CSQA | 2 | OCR | 2% | -1.0 [-2.0, 0.0] n.s. | -7.7 [-9.4, -6.0] |
| CSQA | 2 | OCR | 5% | -2.0 [-3.4, -0.8] | -9.6 [-11.5, -7.8] |
| CSQA | 2 | OCR | 10% | -7.9 [-9.6, -6.2] | -16.4 [-18.5, -14.3] |

- On CommonsenseQA the decoder loses 0.1 to 2.3 points up to 5% noise and 2.2 to 7.9 at 10%. The LoRA's own reading loses 0.1 to 12.0 up to 5% and 10.1 to 18.1 at 10%.
- On GSM8K both lose more: the decoder 6.6 to 11.0 at 2% and 22.7 to 33.2 at 10%, the LoRA 9.6 to 11.5 and 37.9 to 39.2. On clean GSM8K both lose about 3 points (decoder 2.7 and 3.4, LoRA 3.0 and 2.5).

### Not as planned

- One job (628774, Grade 2 seed 0) started on the slow GPU of node g004 and was cancelled after 13 minutes and resubmitted elsewhere (628793); the answering script resumed from its saved items.
- The gated arm answers only the liblouis side with the LoRA and reuses its decoder-output answers for the rest, instead of answering full gated files. The per-item inputs are identical; only batching differs.

### Reproduce

```
python scripts/nc_rva_inputs.py                                   # exp/nc/g{1,2}/inputs_gated_rules
sbatch ... scripts/gpu_run.sbatch bash scripts/nc_rva_job.sh G S    # G in 1 2, S in 0 1 2; jobs 628771 to 628776, 628793
python scripts/nc_rva_ci.py --out exp/nc/ablation/read_vs_answer.json > exp/nc/ablation/read_vs_answer_tables.md
```

Runs: `exp/phaseC/g{1,2}_plainnz_lora_s{0,1,2}/eval_dec`, `eval_dec_curve`, `eval_gated_rules`; intervals in `exp/nc/ablation/read_vs_answer.json`. Code commit e6f68ec (inputs, job, gate helper with test in `tests/test_nc_qgate.py`); each result file records its command, commit and job. liblouis 3.32.0.

GPU time for this section: 7.6 hours, all LoRA answering. All three sections together: 39.4 hours.

## Three reader seeds (added 2026-12-14)

**Coverage: all 40 cells now have three reader seeds, with the LoRA and with the stock model answering.** Reader seeds 1 and 2 were decoded at 2% and 5% noise on the same noisy items as seed 0, each with its own dev-tuned settings. The gate and the component variants were not run on seeds 1 and 2: every gated number and every component-ablation number in this report is still reader seed 0 only.

**Results (reader averaged per item over seeds 0, 1, 2; LoRA over its three seeds; paired bootstrap, 10,000 resamples, seed 0; rounded once from unrounded values).**

1. **With the answerer fixed, the reader is ahead of the LoRA reading braille in 32 of 40 cells, level in 7 and behind in 1.** By rate, ahead / level / behind: 1 / 2 / 1 clean, 7 / 5 / 0 at 2%, 12 / 0 / 0 at 5%, 12 / 0 / 0 at 10%. The lead is 1.8 to 10.5 points at 5% and 3.6 to 16.2 at 10%.
2. **The one cell behind is clean Grade 1 GSM8K: -1.2 [-2.5, -0.0].** By reader seed it is +0.4 n.s., -1.2 n.s. and -2.9 [-4.4, -1.4]; seed 0 was the best of three on this cell. So "never the worse reader" holds from 2% noise upward and on three of four clean cells, not on clean Grade 1 GSM8K.
3. **Single reader seeds agree with the average from 5% upward.** At 10% every seed is ahead in all 12 cells. At 5% seeds 0 and 2 are ahead in all 12 and seed 1 in 11 (Grade 1 CommonsenseQA OCR is level, +1.6 [-0.0, 3.2]). At 2% the seeds give 7 / 5 / 0, 7 / 5 / 0 and 6 / 6 / 0, and no seed is behind in any noisy cell.
4. **Reader then LoRA minus reader then stock is +2.7 to +11.6 in all 40 cells**, every interval above zero (smallest lower bound +0.9).
5. **Reader then stock minus pipeline:** +4.5 to +12.7 at 2% and +8.9 to +28.8 at 5%, every interval above zero (smallest lower bounds +2.3 and +6.2); +15.0 to +37.9 at 10%.
6. **Reader then stock (no gate) against the LoRA reading braille**, ahead / level / behind: 0 / 1 / 3 clean, 0 / 5 / 7 at 2%, 2 / 6 / 4 at 5%, 6 / 5 / 1 at 10%. These are the same counts as the gated single-seed system gave at 2% and 5%.
7. **Spread across reader seeds** (sample standard deviation of accuracy): at most 1.65 points for reader then LoRA (Grade 1 GSM8K, 2% writing) and 1.57 for reader then stock (Grade 1 GSM8K, 2% flips). Grade 1 GSM8K at 0% and 2% is where the seeds differ most (1.0 to 1.7); elsewhere the spread is at most 1.3.

### What was run

- Decoding at 2% and 5% for reader seeds 1 and 2: `scripts/nc_ablation_decode.py --variants e` on `data/curve_inputs`, with each seed's `dev/e123_Qwen3-1.7B.json`, into `exp/nc/seeds/s{1,2}/g{1,2}/inputs_curve`.
- LoRA answering (three LoRA seeds, matching grade) from each reader seed's print: clean and 10% in `exp/phaseC/g{g}_plainnz_lora_s{l}/eval_dec_r{r}`, `eval_dec_csqa_r{r}`, `eval_dec_clean_r{r}`; 2% and 5% in `eval_dec_curve_r{r}{p,w,o}`.
- Stock answering at 2% and 5%: `exp/nc/seeds/s{1,2}/g{1,2}/qa_curve_8k_{p,w,o}`. Clean and 10% stock answers for seeds 1 and 2 already existed.
- Job script `scripts/nc_seeds3_job.sh`; intervals `scripts/nc_seeds3_ci.py`, output `exp/nc/ablation/seeds3.json`. Same answering command as everywhere else (8,192 tokens, thinking off). liblouis 3.32.0. Code commits 38e0d18 and the two after it; every result file records its command, commit and job.

### Not as planned

- The component variants on seeds 1 and 2 (lowest priority) were cancelled before starting: the partition was congested and they could not have finished in time.
- I lowered the queue priority of some of my own jobs with `scontrol update nice=`, which on this cluster removes a large default priority credit. The affected reader-seed-1 decodes sat for about an hour until I resubmitted them. No result is affected; it cost wall time only.
- 43 jobs show FAILED in Slurm from the vLLM teardown abort after their outputs were written. All 48 decoded files, 48 stock answer files and 240 LoRA answer files for seeds 1 and 2 are full length.

GPU time for this section: 41.1 hours (decoding 27.4, LoRA answering 13.4, stock answering 0.4). All sections together: 80.5 hours.

### coverage: reader seeds available per cell (LoRA answering / stock answering)

| Rate | Cells | Cells with 3 reader seeds, LoRA answering | Cells with 3 reader seeds, stock answering |
|---|---|---|---|
| 0% | 4 | 4 | 4 |
| 2% | 12 | 12 | 12 |
| 5% | 12 | 12 | 12 |
| 10% | 12 | 12 | 12 |

### (iv) tab:rva with the reader averaged over its seeds

| Task | Grade | Noise | Rate | Fine-tuned from braille | Fine-tuned from reader's print | Stock from reader's print | Reading gain | Reader seeds (fine-tuned / stock) | sd over reader seeds (fine-tuned / stock) |
|---|---|---|---|---|---|---|---|---|---|
| GSM8K | 1 | clean | 0% | 86.0 | 84.8 | 78.0 | -1.2* | 0/1/2 / 0/1/2 | 1.62 / 1.25 |
| GSM8K | 1 | flips | 2% | 78.5 | 81.0 | 74.1 | +2.5* | 0/1/2 / 0/1/2 | 1.49 / 1.57 |
| GSM8K | 1 | flips | 5% | 68.2 | 75.3 | 68.9 | +7.1* | 0/1/2 / 0/1/2 | 1.16 / 0.97 |
| GSM8K | 1 | flips | 10% | 51.0 | 65.1 | 59.1 | +14.1* | 0/1/2 / 0/1/2 | 1.06 / 1.19 |
| GSM8K | 1 | writing | 2% | 78.6 | 78.8 | 73.0 | +0.3 | 0/1/2 / 0/1/2 | 1.65 / 1.56 |
| GSM8K | 1 | writing | 5% | 69.1 | 74.4 | 67.3 | +5.2* | 0/1/2 / 0/1/2 | 1.34 / 1.03 |
| GSM8K | 1 | writing | 10% | 51.1 | 62.8 | 56.1 | +11.7* | 0/1/2 / 0/1/2 | 0.96 / 0.42 |
| GSM8K | 1 | OCR | 2% | 78.0 | 78.1 | 71.3 | +0.1 | 0/1/2 / 0/1/2 | 1.05 / 1.07 |
| GSM8K | 1 | OCR | 5% | 64.4 | 67.2 | 60.9 | +2.8* | 0/1/2 / 0/1/2 | 0.44 / 0.84 |
| GSM8K | 1 | OCR | 10% | 50.8 | 56.1 | 49.2 | +5.2* | 0/1/2 / 0/1/2 | 0.62 / 0.90 |
| GSM8K | 2 | clean | 0% | 84.0 | 83.0 | 80.0 | -1.0 | 0/1/2 / 0/1/2 | 0.25 / 0.45 |
| GSM8K | 2 | flips | 2% | 76.9 | 79.4 | 76.4 | +2.5* | 0/1/2 / 0/1/2 | 0.41 / 0.49 |
| GSM8K | 2 | flips | 5% | 64.1 | 72.6 | 68.9 | +8.4* | 0/1/2 / 0/1/2 | 0.33 / 0.83 |
| GSM8K | 2 | flips | 10% | 47.3 | 63.5 | 59.9 | +16.2* | 0/1/2 / 0/1/2 | 0.35 / 0.61 |
| GSM8K | 2 | writing | 2% | 75.3 | 78.3 | 75.6 | +3.0* | 0/1/2 / 0/1/2 | 0.66 / 0.54 |
| GSM8K | 2 | writing | 5% | 64.0 | 71.6 | 68.3 | +7.6* | 0/1/2 / 0/1/2 | 0.23 / 0.19 |
| GSM8K | 2 | writing | 10% | 47.3 | 60.1 | 55.7 | +12.7* | 0/1/2 / 0/1/2 | 0.25 / 0.36 |
| GSM8K | 2 | OCR | 2% | 75.0 | 75.5 | 71.3 | +0.6 | 0/1/2 / 0/1/2 | 0.28 / 0.34 |
| GSM8K | 2 | OCR | 5% | 62.3 | 67.3 | 64.3 | +5.1* | 0/1/2 / 0/1/2 | 0.05 / 0.57 |
| GSM8K | 2 | OCR | 10% | 48.5 | 53.0 | 50.1 | +4.5* | 0/1/2 / 0/1/2 | 0.29 / 0.19 |
| CSQA | 1 | clean | 0% | 74.9 | 74.7 | 67.9 | -0.2 | 0/1/2 / 0/1/2 | 0.11 / 0.13 |
| CSQA | 1 | flips | 2% | 73.2 | 74.7 | 67.6 | +1.5* | 0/1/2 / 0/1/2 | 0.11 / 0.16 |
| CSQA | 1 | flips | 5% | 70.5 | 74.2 | 65.5 | +3.7* | 0/1/2 / 0/1/2 | 0.13 / 0.37 |
| CSQA | 1 | flips | 10% | 63.5 | 73.0 | 63.5 | +9.4* | 0/1/2 / 0/1/2 | 0.15 / 0.05 |
| CSQA | 1 | writing | 2% | 74.0 | 74.2 | 66.6 | +0.2 | 0/1/2 / 0/1/2 | 0.17 / 0.13 |
| CSQA | 1 | writing | 5% | 70.7 | 73.7 | 66.1 | +3.0* | 0/1/2 / 0/1/2 | 0.25 / 0.38 |
| CSQA | 1 | writing | 10% | 64.5 | 71.4 | 63.1 | +6.9* | 0/1/2 / 0/1/2 | 0.55 / 0.83 |
| CSQA | 1 | OCR | 2% | 73.7 | 74.2 | 66.6 | +0.5 | 0/1/2 / 0/1/2 | 0.56 / 0.25 |
| CSQA | 1 | OCR | 5% | 71.0 | 72.8 | 63.4 | +1.8* | 0/1/2 / 0/1/2 | 0.26 / 0.31 |
| CSQA | 1 | OCR | 10% | 64.9 | 68.6 | 56.9 | +3.6* | 0/1/2 / 0/1/2 | 0.47 / 0.59 |
| CSQA | 2 | clean | 0% | 69.4 | 75.6 | 68.0 | +6.1* | 0/1/2 / 0/1/2 | 0.14 / 0.13 |
| CSQA | 2 | flips | 2% | 68.2 | 75.0 | 67.4 | +6.8* | 0/1/2 / 0/1/2 | 0.07 / 0.17 |
| CSQA | 2 | flips | 5% | 63.8 | 74.4 | 66.0 | +10.5* | 0/1/2 / 0/1/2 | 0.14 / 0.19 |
| CSQA | 2 | flips | 10% | 57.8 | 72.3 | 63.3 | +14.6* | 0/1/2 / 0/1/2 | 0.58 / 0.58 |
| CSQA | 2 | writing | 2% | 67.0 | 75.3 | 68.0 | +8.4* | 0/1/2 / 0/1/2 | 0.29 / 0.09 |
| CSQA | 2 | writing | 5% | 65.6 | 74.1 | 65.9 | +8.5* | 0/1/2 / 0/1/2 | 0.47 / 0.29 |
| CSQA | 2 | writing | 10% | 57.8 | 72.2 | 62.5 | +14.4* | 0/1/2 / 0/1/2 | 0.48 / 0.61 |
| CSQA | 2 | OCR | 2% | 68.2 | 74.5 | 66.7 | +6.4* | 0/1/2 / 0/1/2 | 0.29 / 0.37 |
| CSQA | 2 | OCR | 5% | 66.2 | 73.7 | 64.2 | +7.5* | 0/1/2 / 0/1/2 | 0.49 / 0.83 |
| CSQA | 2 | OCR | 10% | 59.5 | 68.1 | 57.2 | +8.6* | 0/1/2 / 0/1/2 | 0.57 / 0.86 |

### (i) reader then LoRA minus LoRA reading braille

| Task | Grade | Noise | Rate | Reader seeds averaged | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|---|---|---|---|
| GSM8K | 1 | clean | 0% | -1.2 [-2.5, -0.0] | +0.4 [-0.9, 1.6] n.s. | -1.2 [-2.7, 0.2] n.s. | -2.9 [-4.4, -1.4] |
| GSM8K | 1 | flips | 2% | +2.5 [1.0, 4.1] | +3.9 [2.3, 5.5] | +2.8 [1.0, 4.4] | +0.9 [-0.9, 2.7] n.s. |
| GSM8K | 1 | flips | 5% | +7.1 [5.3, 8.8] | +8.2 [6.5, 10.0] | +7.1 [5.1, 8.9] | +5.9 [3.9, 7.9] |
| GSM8K | 1 | flips | 10% | +14.1 [12.1, 16.0] | +14.7 [12.6, 16.7] | +14.7 [12.6, 16.8] | +12.8 [10.6, 15.0] |
| GSM8K | 1 | writing | 2% | +0.3 [-1.4, 1.8] n.s. | +2.0 [0.4, 3.6] | -0.1 [-1.8, 1.6] n.s. | -1.2 [-3.1, 0.6] n.s. |
| GSM8K | 1 | writing | 5% | +5.2 [3.6, 6.9] | +6.4 [4.6, 8.1] | +5.6 [3.7, 7.5] | +3.8 [1.8, 5.7] |
| GSM8K | 1 | writing | 10% | +11.7 [9.7, 13.6] | +12.2 [10.1, 14.3] | +12.2 [10.1, 14.3] | +10.5 [8.3, 12.7] |
| GSM8K | 1 | OCR | 2% | +0.1 [-1.5, 1.7] n.s. | +1.2 [-0.5, 2.8] n.s. | +0.1 [-1.7, 1.9] n.s. | -0.9 [-2.8, 0.9] n.s. |
| GSM8K | 1 | OCR | 5% | +2.8 [1.0, 4.5] | +3.2 [1.4, 5.0] | +2.8 [0.9, 4.8] | +2.3 [0.3, 4.3] |
| GSM8K | 1 | OCR | 10% | +5.2 [3.3, 7.1] | +5.0 [2.9, 7.1] | +5.9 [3.8, 8.1] | +4.8 [2.7, 6.9] |
| GSM8K | 2 | clean | 0% | -1.0 [-2.3, 0.4] n.s. | -0.9 [-2.4, 0.6] n.s. | -0.8 [-2.2, 0.7] n.s. | -1.2 [-2.8, 0.3] n.s. |
| GSM8K | 2 | flips | 2% | +2.5 [1.0, 4.1] | +2.7 [1.1, 4.3] | +2.8 [1.1, 4.6] | +2.1 [0.4, 3.8] |
| GSM8K | 2 | flips | 5% | +8.4 [6.6, 10.2] | +8.1 [6.1, 10.0] | +8.5 [6.6, 10.4] | +8.7 [6.8, 10.6] |
| GSM8K | 2 | flips | 10% | +16.2 [14.1, 18.2] | +16.5 [14.4, 18.7] | +16.2 [14.0, 18.3] | +15.8 [13.6, 17.9] |
| GSM8K | 2 | writing | 2% | +3.0 [1.5, 4.5] | +3.2 [1.6, 4.9] | +3.5 [1.8, 5.1] | +2.2 [0.5, 3.9] |
| GSM8K | 2 | writing | 5% | +7.6 [5.8, 9.5] | +7.8 [5.8, 9.7] | +7.3 [5.4, 9.4] | +7.7 [5.8, 9.7] |
| GSM8K | 2 | writing | 10% | +12.7 [10.7, 14.8] | +12.5 [10.3, 14.6] | +12.7 [10.5, 14.9] | +13.0 [10.8, 15.2] |
| GSM8K | 2 | OCR | 2% | +0.6 [-1.0, 2.1] n.s. | +0.6 [-1.2, 2.3] n.s. | +0.9 [-0.8, 2.6] n.s. | +0.3 [-1.4, 2.0] n.s. |
| GSM8K | 2 | OCR | 5% | +5.1 [3.2, 7.0] | +5.0 [3.0, 7.1] | +5.1 [3.1, 7.2] | +5.1 [3.0, 7.1] |
| GSM8K | 2 | OCR | 10% | +4.5 [2.6, 6.4] | +4.8 [2.8, 6.8] | +4.3 [2.2, 6.3] | +4.3 [2.2, 6.4] |
| CSQA | 1 | clean | 0% | -0.2 [-1.3, 0.8] n.s. | -0.2 [-1.3, 1.0] n.s. | -0.4 [-1.5, 0.8] n.s. | -0.2 [-1.3, 1.0] n.s. |
| CSQA | 1 | flips | 2% | +1.5 [0.2, 2.8] | +1.4 [-0.0, 2.8] n.s. | +1.5 [0.1, 2.9] | +1.6 [0.2, 3.0] |
| CSQA | 1 | flips | 5% | +3.7 [2.1, 5.3] | +3.8 [2.2, 5.5] | +3.6 [2.0, 5.2] | +3.7 [2.1, 5.3] |
| CSQA | 1 | flips | 10% | +9.4 [7.5, 11.4] | +9.3 [7.3, 11.3] | +9.6 [7.5, 11.6] | +9.4 [7.4, 11.5] |
| CSQA | 1 | writing | 2% | +0.2 [-1.1, 1.6] n.s. | +0.1 [-1.4, 1.4] n.s. | +0.3 [-1.1, 1.7] n.s. | +0.4 [-1.0, 1.7] n.s. |
| CSQA | 1 | writing | 5% | +3.0 [1.5, 4.5] | +2.8 [1.2, 4.3] | +3.3 [1.7, 4.9] | +2.9 [1.3, 4.5] |
| CSQA | 1 | writing | 10% | +6.9 [5.0, 8.8] | +6.4 [4.3, 8.4] | +6.8 [4.8, 8.8] | +7.5 [5.4, 9.5] |
| CSQA | 1 | OCR | 2% | +0.5 [-0.8, 1.8] n.s. | -0.0 [-1.4, 1.4] n.s. | +1.1 [-0.2, 2.5] n.s. | +0.5 [-0.9, 1.8] n.s. |
| CSQA | 1 | OCR | 5% | +1.8 [0.3, 3.3] | +1.7 [0.1, 3.4] | +1.6 [-0.0, 3.2] n.s. | +2.1 [0.4, 3.7] |
| CSQA | 1 | OCR | 10% | +3.6 [1.8, 5.4] | +3.2 [1.2, 5.2] | +4.1 [2.2, 6.1] | +3.5 [1.5, 5.5] |
| CSQA | 2 | clean | 0% | +6.1 [4.6, 7.7] | +6.3 [4.8, 7.9] | +6.0 [4.4, 7.6] | +6.1 [4.5, 7.7] |
| CSQA | 2 | flips | 2% | +6.8 [5.2, 8.4] | +6.7 [5.1, 8.4] | +6.8 [5.1, 8.5] | +6.9 [5.2, 8.5] |
| CSQA | 2 | flips | 5% | +10.5 [8.7, 12.4] | +10.4 [8.5, 12.3] | +10.7 [8.8, 12.6] | +10.5 [8.6, 12.4] |
| CSQA | 2 | flips | 10% | +14.6 [12.6, 16.5] | +14.1 [12.1, 16.2] | +15.2 [13.1, 17.3] | +14.4 [12.3, 16.4] |
| CSQA | 2 | writing | 2% | +8.4 [6.6, 10.2] | +8.1 [6.3, 9.9] | +8.7 [6.9, 10.5] | +8.4 [6.5, 10.2] |
| CSQA | 2 | writing | 5% | +8.5 [6.7, 10.4] | +8.8 [6.9, 10.8] | +8.0 [6.1, 9.9] | +8.7 [6.9, 10.7] |
| CSQA | 2 | writing | 10% | +14.4 [12.2, 16.5] | +14.8 [12.6, 17.0] | +14.4 [12.2, 16.6] | +13.8 [11.6, 16.0] |
| CSQA | 2 | OCR | 2% | +6.4 [4.7, 8.1] | +6.7 [4.9, 8.5] | +6.1 [4.3, 7.9] | +6.3 [4.6, 8.1] |
| CSQA | 2 | OCR | 5% | +7.5 [5.6, 9.4] | +7.6 [5.7, 9.6] | +7.9 [6.0, 9.8] | +6.9 [5.0, 8.9] |
| CSQA | 2 | OCR | 10% | +8.6 [6.6, 10.6] | +8.5 [6.3, 10.6] | +8.1 [5.9, 10.2] | +9.2 [7.1, 11.3] |

### (i) counts: reader then LoRA against LoRA reading braille, ahead / level / behind

| Rate | Cells | Reader seeds averaged | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|---|---|
| 0% | 4 | 1 / 2 / 1 | 1 / 3 / 0 | 1 / 3 / 0 | 1 / 2 / 1 |
| 2% | 12 | 7 / 5 / 0 | 7 / 5 / 0 | 7 / 5 / 0 | 6 / 6 / 0 |
| 5% | 12 | 12 / 0 / 0 | 12 / 0 / 0 | 11 / 1 / 0 | 12 / 0 / 0 |
| 10% | 12 | 12 / 0 / 0 | 12 / 0 / 0 | 12 / 0 / 0 | 12 / 0 / 0 |

### (ii) reader then LoRA minus reader then stock

40 cells: +2.7 to +11.6; smallest lower bound +0.9; cells whose interval contains zero: 0.

Standard deviation across reader seeds (sample): reader then LoRA at most 1.65 (gsm8k_g1_w_2); reader then stock at most 1.57 (gsm8k_g1_p_2).

### (iii) and (iv) tab:curve, reader column on its seeds: reader then stock

| Task | Grade | Noise | Rate | Pipeline | Reader (stock answers) | Fine-tuned (braille) | Reader minus pipeline | Reader minus fine-tuned | Reader seeds |
|---|---|---|---|---|---|---|---|---|---|
| GSM8K | 1 | clean | 0% | 81.5 | 78.0 | 86.0 | -3.5 [-4.5, -2.6] | -8.1 [-10.0, -6.1] | 0/1/2 |
| GSM8K | 1 | flips | 2% | 61.4 | 74.1 | 78.5 | +12.7 [10.1, 15.3] | -4.4 [-6.6, -2.3] | 0/1/2 |
| GSM8K | 1 | flips | 5% | 41.6 | 68.9 | 68.2 | +27.3 [24.4, 30.2] | +0.7 [-1.6, 3.0] n.s. | 0/1/2 |
| GSM8K | 1 | flips | 10% | 21.2 | 59.1 | 51.0 | +37.9 [35.1, 40.6] | +8.1 [5.7, 10.4] | 0/1/2 |
| GSM8K | 1 | writing | 2% | 63.1 | 73.0 | 78.6 | +9.9 [7.5, 12.4] | -5.6 [-7.6, -3.5] | 0/1/2 |
| GSM8K | 1 | writing | 5% | 45.3 | 67.3 | 69.1 | +22.1 [19.3, 24.9] | -1.8 [-3.9, 0.4] n.s. | 0/1/2 |
| GSM8K | 1 | writing | 10% | 23.5 | 56.1 | 51.1 | +32.6 [29.9, 35.3] | +5.0 [2.8, 7.2] | 0/1/2 |
| GSM8K | 1 | OCR | 2% | 64.5 | 71.3 | 78.0 | +6.7 [4.4, 9.1] | -6.7 [-8.8, -4.6] | 0/1/2 |
| GSM8K | 1 | OCR | 5% | 42.4 | 60.9 | 64.4 | +18.5 [15.8, 21.1] | -3.6 [-5.7, -1.4] | 0/1/2 |
| GSM8K | 1 | OCR | 10% | 26.6 | 49.2 | 50.8 | +22.5 [20.1, 25.0] | -1.7 [-3.9, 0.6] n.s. | 0/1/2 |
| GSM8K | 2 | clean | 0% | 80.7 | 80.0 | 84.0 | -0.8 [-1.7, 0.2] n.s. | -4.0 [-6.0, -2.0] | 0/1/2 |
| GSM8K | 2 | flips | 2% | 63.7 | 76.4 | 76.9 | +12.7 [10.2, 15.1] | -0.5 [-2.6, 1.6] n.s. | 0/1/2 |
| GSM8K | 2 | flips | 5% | 40.1 | 68.9 | 64.1 | +28.8 [26.0, 31.6] | +4.7 [2.6, 7.0] | 0/1/2 |
| GSM8K | 2 | flips | 10% | 22.9 | 59.9 | 47.3 | +37.0 [34.2, 39.8] | +12.7 [10.4, 14.9] | 0/1/2 |
| GSM8K | 2 | writing | 2% | 63.3 | 75.6 | 75.3 | +12.3 [9.9, 14.6] | +0.3 [-1.8, 2.4] n.s. | 0/1/2 |
| GSM8K | 2 | writing | 5% | 44.9 | 68.3 | 64.0 | +23.5 [20.8, 26.2] | +4.3 [2.1, 6.5] | 0/1/2 |
| GSM8K | 2 | writing | 10% | 23.5 | 55.7 | 47.3 | +32.2 [29.5, 34.8] | +8.4 [6.1, 10.7] | 0/1/2 |
| GSM8K | 2 | OCR | 2% | 63.7 | 71.3 | 75.0 | +7.6 [5.5, 9.8] | -3.6 [-5.7, -1.6] | 0/1/2 |
| GSM8K | 2 | OCR | 5% | 47.0 | 64.3 | 62.3 | +17.3 [14.8, 19.9] | +2.0 [-0.2, 4.4] n.s. | 0/1/2 |
| GSM8K | 2 | OCR | 10% | 29.0 | 50.1 | 48.5 | +21.1 [18.5, 23.7] | +1.5 [-0.5, 3.6] n.s. | 0/1/2 |
| CSQA | 1 | clean | 0% | 68.1 | 67.9 | 74.9 | -0.2 [-0.7, 0.3] n.s. | -7.0 [-9.4, -4.7] | 0/1/2 |
| CSQA | 1 | flips | 2% | 59.5 | 67.6 | 73.2 | +8.0 [5.6, 10.5] | -5.7 [-8.1, -3.2] | 0/1/2 |
| CSQA | 1 | flips | 5% | 47.7 | 65.5 | 70.5 | +17.8 [14.9, 20.9] | -5.0 [-7.5, -2.4] | 0/1/2 |
| CSQA | 1 | flips | 10% | 36.0 | 63.5 | 63.5 | +27.5 [24.2, 30.7] | -0.0 [-2.8, 2.8] n.s. | 0/1/2 |
| CSQA | 1 | writing | 2% | 60.3 | 66.6 | 74.0 | +6.3 [4.1, 8.5] | -7.4 [-9.7, -5.1] | 0/1/2 |
| CSQA | 1 | writing | 5% | 49.0 | 66.1 | 70.7 | +17.1 [14.1, 20.1] | -4.6 [-7.1, -2.2] | 0/1/2 |
| CSQA | 1 | writing | 10% | 38.7 | 63.1 | 64.5 | +24.4 [21.1, 27.6] | -1.4 [-4.0, 1.1] n.s. | 0/1/2 |
| CSQA | 1 | OCR | 2% | 62.1 | 66.6 | 73.7 | +4.5 [2.3, 6.8] | -7.1 [-9.4, -4.7] | 0/1/2 |
| CSQA | 1 | OCR | 5% | 54.5 | 63.4 | 71.0 | +8.9 [6.2, 11.5] | -7.6 [-10.2, -5.2] | 0/1/2 |
| CSQA | 1 | OCR | 10% | 40.2 | 56.9 | 64.9 | +16.7 [13.7, 19.7] | -8.0 [-10.7, -5.4] | 0/1/2 |
| CSQA | 2 | clean | 0% | 68.1 | 68.0 | 69.4 | -0.0 [-0.5, 0.5] n.s. | -1.4 [-3.8, 1.1] n.s. | 0/1/2 |
| CSQA | 2 | flips | 2% | 59.1 | 67.4 | 68.2 | +8.2 [5.8, 10.7] | -0.8 [-3.3, 1.8] n.s. | 0/1/2 |
| CSQA | 2 | flips | 5% | 46.7 | 66.0 | 63.8 | +19.3 [16.3, 22.3] | +2.2 [-0.5, 4.8] n.s. | 0/1/2 |
| CSQA | 2 | flips | 10% | 36.8 | 63.3 | 57.8 | +26.5 [23.1, 29.8] | +5.5 [2.7, 8.2] | 0/1/2 |
| CSQA | 2 | writing | 2% | 61.3 | 68.0 | 67.0 | +6.7 [4.6, 8.9] | +1.0 [-1.5, 3.6] n.s. | 0/1/2 |
| CSQA | 2 | writing | 5% | 49.6 | 65.9 | 65.6 | +16.2 [13.3, 19.2] | +0.2 [-2.4, 2.9] n.s. | 0/1/2 |
| CSQA | 2 | writing | 10% | 37.3 | 62.5 | 57.8 | +25.1 [21.8, 28.4] | +4.6 [1.9, 7.4] | 0/1/2 |
| CSQA | 2 | OCR | 2% | 61.2 | 66.7 | 68.2 | +5.5 [3.5, 7.6] | -1.5 [-4.1, 1.1] n.s. | 0/1/2 |
| CSQA | 2 | OCR | 5% | 52.8 | 64.2 | 66.2 | +11.4 [8.7, 14.1] | -2.0 [-4.7, 0.8] n.s. | 0/1/2 |
| CSQA | 2 | OCR | 10% | 42.3 | 57.2 | 59.5 | +15.0 [11.9, 18.0] | -2.3 [-5.0, 0.4] n.s. | 0/1/2 |

### (iii) reader then stock: ranges and counts

| Rate | Cells | Reader minus pipeline, range | Smallest lower bound | Reader against fine-tuned reading braille: ahead / level / behind |
|---|---|---|---|---|
| 0% | 4 | -3.5 to -0.0 | -4.5 | 0 / 1 / 3 |
| 2% | 12 | +4.5 to +12.7 | +2.3 | 0 / 5 / 7 |
| 5% | 12 | +8.9 to +28.8 | +6.2 | 2 / 6 / 4 |
| 10% | 12 | +15.0 to +37.9 | +11.9 | 6 / 5 / 1 |
