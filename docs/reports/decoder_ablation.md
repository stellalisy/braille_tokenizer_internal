# Decoder component ablation and a question-level clean/noisy gate (2026-12-14)

**Results.**

1. **The LLM print prior carries the decoder on question answering. Removing the braille prior changes nothing measurable.** Variant (d), reader + channel + LLM prior, is within -0.7 to +0.6 points of the full decoder in all 16 cells, and no interval excludes zero.
2. **Without any LLM, the braille prior alone gives 38% to 80% of the full decoder's gain over the reader.** Variant (c) is 7.0 to 35.3 points above the liblouis pipeline in every noisy cell and 3.0 to 9.4 points below the full decoder. Against the noise-trained LoRA it leads on GSM8K under flips (+5.5, +7.5) and Grade 2 writing noise (+4.5), ties on Grade 1 writing noise, and trails under OCR noise and in every noisy CommonsenseQA cell (-3.1 to -15.2).
3. **The channel without a prior does not help.** Variant (b) is 0.0 to 4.9 points below the reader's top reading in the noisy cells (point differences), as on dev words.
4. **The clean GSM8K cost comes from the priors.** The reader alone and reader + channel match the pipeline on clean input (-0.1 to +0.5, no interval excludes zero). Each prior alone costs 0.5 to 1.9 points and the full decoder 0.8 to 2.3; in Grade 2 only the braille prior's cost is significant.
5. **A question-level gate with no LLM removes the clean cost.** Routing questions judged clean to liblouis and the rest to the full decoder gives 81.4 and 80.9 on clean GSM8K (pipeline 81.5 and 80.7; decoder 79.2 and 80.0) and leaves the 10% noise cells within 0.1 points of the decoder, except Grade 2 CommonsenseQA under OCR noise (-0.5 [-0.9, -0.2]). The gate misses 0.0 to 0.9% of noisy questions at 10% noise, 0.8 to 7.2% at 5%, and 6.2 to 28.2% at 2%.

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
| CSQA | 1 | flips | 36.0 | 46.3 | 44.5 | 54.1 | 63.6 | 63.5 | 63.5 |
| CSQA | 1 | writing | 38.7 | 49.2 | 44.3 | 54.8 | 62.5 | 62.2 | 64.5 |
| CSQA | 1 | OCR | 40.2 | 43.4 | 42.4 | 49.8 | 56.9 | 56.4 | 65.0 |
| CSQA | 2 | clean | 68.1 | 67.7 | 67.7 | 67.7 | 68.5 | 68.1 | 69.4 |
| CSQA | 2 | flips | 36.8 | 45.0 | 45.0 | 54.6 | 62.0 | 62.7 | 57.8 |
| CSQA | 2 | writing | 37.4 | 47.0 | 43.9 | 53.6 | 63.0 | 62.8 | 57.8 |
| CSQA | 2 | OCR | 42.3 | 44.5 | 42.8 | 49.3 | 57.2 | 57.2 | 59.5 |

LoRA is the noise-trained plain LoRA, per-item mean over three seeds.

### Variant minus pipeline (liblouis + model)

| Data | Gr. | Input | (a) | (b) | (c) | (d) | (e) |
|---|---|---|---|---|---|---|---|
| GSM8K | 1 | clean | +0.3 [-0.4, 1.0] n.s. | -0.1 [-0.8, 0.5] n.s. | -1.7 [-2.8, -0.8] | -1.9 [-2.7, -1.1] | -2.3 [-3.3, -1.3] |
| GSM8K | 1 | flips | +26.5 [23.9, 29.2] | +23.3 [20.7, 25.9] | +35.3 [32.5, 38.1] | +38.7 [35.7, 41.5] | +38.3 [35.3, 41.2] |
| GSM8K | 1 | writing | +20.3 [17.7, 23.0] | +18.6 [16.0, 21.2] | +29.6 [26.8, 32.5] | +33.4 [30.6, 36.4] | +32.8 [29.9, 35.7] |
| GSM8K | 1 | OCR | +7.4 [5.1, 9.9] | +6.8 [4.5, 9.1] | +15.8 [13.3, 18.4] | +23.1 [20.5, 25.7] | +22.8 [20.2, 25.6] |
| GSM8K | 2 | clean | +0.5 [-0.6, 1.5] n.s. | +0.4 [-0.7, 1.4] n.s. | -1.8 [-3.2, -0.5] | -0.5 [-1.5, 0.5] n.s. | -0.8 [-1.9, 0.3] n.s. |
| GSM8K | 2 | flips | +21.2 [18.6, 23.9] | +18.0 [15.5, 20.6] | +31.9 [29.0, 34.8] | +37.6 [34.6, 40.5] | +37.0 [34.0, 40.0] |
| GSM8K | 2 | writing | +13.8 [11.2, 16.4] | +13.0 [10.7, 15.5] | +28.3 [25.5, 31.1] | +32.1 [29.3, 35.0] | +31.9 [29.1, 34.7] |
| GSM8K | 2 | OCR | +5.0 [2.6, 7.3] | +5.0 [2.7, 7.2] | +13.3 [10.5, 16.0] | +21.7 [18.8, 24.5] | +21.1 [18.3, 23.9] |
| CSQA | 1 | clean | -0.2 [-0.6, 0.0] n.s. | +0.0 [0.0, 0.0] n.s. | -1.1 [-2.1, -0.2] | -0.1 [-0.5, 0.2] n.s. | -0.1 [-0.6, 0.4] n.s. |
| CSQA | 1 | flips | +10.2 [7.0, 13.3] | +8.5 [5.6, 11.5] | +18.1 [14.9, 21.2] | +27.6 [24.2, 31.0] | +27.5 [24.1, 30.9] |
| CSQA | 1 | writing | +10.5 [7.4, 13.5] | +5.6 [2.6, 8.6] | +16.1 [12.9, 19.2] | +23.8 [20.4, 27.1] | +23.4 [20.1, 26.8] |
| CSQA | 1 | OCR | +3.2 [0.4, 6.1] | +2.2 [-0.4, 4.8] n.s. | +9.6 [6.4, 12.7] | +16.7 [13.5, 19.9] | +16.2 [13.0, 19.5] |
| CSQA | 2 | clean | -0.4 [-1.1, 0.3] n.s. | -0.4 [-1.1, 0.2] n.s. | -0.3 [-1.5, 0.9] n.s. | +0.4 [-0.2, 1.0] n.s. | +0.0 [-0.6, 0.6] n.s. |
| CSQA | 2 | flips | +8.2 [5.1, 11.3] | +8.3 [5.3, 11.1] | +17.9 [14.4, 21.1] | +25.2 [21.8, 28.8] | +26.0 [22.5, 29.4] |
| CSQA | 2 | writing | +9.7 [6.7, 12.6] | +6.5 [3.7, 9.4] | +16.2 [12.9, 19.5] | +25.6 [22.3, 29.0] | +25.5 [22.0, 28.8] |
| CSQA | 2 | OCR | +2.2 [-0.6, 4.8] n.s. | +0.5 [-2.1, 3.0] n.s. | +7.0 [3.9, 10.1] | +15.0 [11.8, 18.2] | +15.0 [11.8, 18.2] |

### Variant minus full decoder

| Data | Gr. | Input | (a) | (b) | (c) | (d) |
|---|---|---|---|---|---|---|
| GSM8K | 1 | clean | +2.6 [1.5, 3.6] | +2.1 [1.0, 3.3] | +0.5 [-0.6, 1.7] n.s. | +0.4 [-0.7, 1.4] n.s. |
| GSM8K | 1 | flips | -11.8 [-14.4, -9.2] | -15.0 [-17.7, -12.4] | -3.0 [-4.8, -1.1] | +0.4 [-1.0, 1.8] n.s. |
| GSM8K | 1 | writing | -12.5 [-14.9, -10.0] | -14.2 [-16.7, -11.8] | -3.2 [-5.1, -1.3] | +0.6 [-0.9, 2.1] n.s. |
| GSM8K | 1 | OCR | -15.4 [-18.0, -12.7] | -16.0 [-18.7, -13.3] | -7.0 [-9.1, -4.9] | +0.2 [-1.5, 2.0] n.s. |
| GSM8K | 2 | clean | +1.2 [-0.1, 2.5] n.s. | +1.1 [-0.1, 2.4] n.s. | -1.1 [-2.4, 0.3] n.s. | +0.2 [-0.8, 1.3] n.s. |
| GSM8K | 2 | flips | -15.8 [-18.4, -13.0] | -18.9 [-21.7, -16.2] | -5.1 [-7.0, -3.2] | +0.6 [-1.0, 2.2] n.s. |
| GSM8K | 2 | writing | -18.1 [-20.8, -15.5] | -18.9 [-21.5, -16.2] | -3.6 [-5.5, -1.7] | +0.2 [-1.2, 1.7] n.s. |
| GSM8K | 2 | OCR | -16.1 [-18.7, -13.4] | -16.1 [-18.6, -13.4] | -7.8 [-9.9, -5.8] | +0.6 [-1.1, 2.4] n.s. |
| CSQA | 1 | clean | -0.2 [-0.7, 0.4] n.s. | +0.1 [-0.4, 0.6] n.s. | -1.1 [-2.0, -0.1] | +0.0 [-0.5, 0.5] n.s. |
| CSQA | 1 | flips | -17.3 [-20.2, -14.4] | -19.0 [-22.0, -16.0] | -9.4 [-11.8, -7.0] | +0.1 [-1.0, 1.1] n.s. |
| CSQA | 1 | writing | -12.9 [-15.9, -10.0] | -17.9 [-21.0, -14.7] | -7.4 [-9.6, -5.2] | +0.3 [-0.7, 1.4] n.s. |
| CSQA | 1 | OCR | -13.0 [-16.1, -9.9] | -14.0 [-17.1, -10.9] | -6.6 [-9.2, -4.0] | +0.5 [-1.1, 2.0] n.s. |
| CSQA | 2 | clean | -0.4 [-1.2, 0.4] n.s. | -0.4 [-1.2, 0.4] n.s. | -0.3 [-1.6, 0.9] n.s. | +0.4 [-0.1, 1.0] n.s. |
| CSQA | 2 | flips | -17.8 [-20.8, -14.7] | -17.7 [-21.0, -14.4] | -8.1 [-10.7, -5.7] | -0.7 [-2.0, 0.6] n.s. |
| CSQA | 2 | writing | -15.8 [-18.8, -12.8] | -18.9 [-21.9, -15.8] | -9.2 [-11.6, -6.9] | +0.2 [-1.1, 1.3] n.s. |
| CSQA | 2 | OCR | -12.8 [-15.9, -9.7] | -14.5 [-17.5, -11.5] | -7.9 [-10.7, -5.2] | +0.0 [-1.8, 1.8] n.s. |

### Variant minus the three-seed noise-trained LoRA

| Data | Gr. | Input | (c) | (d) | (e) |
|---|---|---|---|---|---|
| GSM8K | 1 | clean | -6.3 [-8.2, -4.3] | -6.4 [-8.5, -4.4] | -6.8 [-8.8, -4.8] |
| GSM8K | 1 | flips | +5.5 [3.0, 8.0] | +8.8 [6.4, 11.3] | +8.5 [6.0, 10.9] |
| GSM8K | 1 | writing | +2.0 [-0.4, 4.4] n.s. | +5.8 [3.3, 8.3] | +5.2 [2.8, 7.6] |
| GSM8K | 1 | OCR | -8.4 [-10.8, -6.0] | -1.2 [-3.5, 1.2] n.s. | -1.4 [-3.9, 1.1] n.s. |
| GSM8K | 2 | clean | -5.1 [-7.2, -3.0] | -3.8 [-5.9, -1.7] | -4.0 [-6.1, -1.9] |
| GSM8K | 2 | flips | +7.5 [5.1, 10.0] | +13.2 [10.8, 15.6] | +12.6 [10.1, 15.1] |
| GSM8K | 2 | writing | +4.5 [2.0, 6.9] | +8.3 [5.9, 10.8] | +8.1 [5.7, 10.6] |
| GSM8K | 2 | OCR | -6.3 [-8.6, -4.0] | +2.1 [-0.2, 4.5] n.s. | +1.5 [-0.8, 3.9] n.s. |
| CSQA | 1 | clean | -8.0 [-10.5, -5.6] | -6.9 [-9.3, -4.6] | -6.9 [-9.3, -4.6] |
| CSQA | 1 | flips | -9.4 [-12.3, -6.5] | +0.1 [-2.8, 3.0] n.s. | +0.0 [-2.9, 2.9] n.s. |
| CSQA | 1 | writing | -9.8 [-12.6, -6.9] | -2.0 [-4.8, 0.7] n.s. | -2.4 [-5.1, 0.4] n.s. |
| CSQA | 1 | OCR | -15.2 [-18.2, -12.0] | -8.0 [-10.9, -5.2] | -8.5 [-11.4, -5.7] |
| CSQA | 2 | clean | -1.7 [-4.3, 0.9] n.s. | -1.0 [-3.5, 1.6] n.s. | -1.4 [-3.9, 1.2] n.s. |
| CSQA | 2 | flips | -3.1 [-6.2, -0.1] | +4.2 [1.3, 7.2] | +5.0 [2.0, 7.9] |
| CSQA | 2 | writing | -4.3 [-7.3, -1.3] | +5.2 [2.3, 7.9] | +5.0 [2.1, 7.8] |
| CSQA | 2 | OCR | -10.2 [-13.3, -7.1] | -2.2 [-5.1, 0.6] n.s. | -2.2 [-5.1, 0.7] n.s. |

### Relative effect sizes

Recovered is (variant - pipeline) / (print - pipeline), with print 83.0 (GSM8K) and 68.3 (CommonsenseQA). The last column is (variant - a) / (e - a).

| Data | Gr. | Input | recovered a / b / c / d / e | share of (e) minus (a): b / c / d |
|---|---|---|---|---|
| GSM8K | 1 | flips | 43 / 38 / 57 / 63 / 62 | -28 / 75 / 103 |
| GSM8K | 1 | writing | 34 / 31 / 50 / 56 / 55 | -14 / 74 / 105 |
| GSM8K | 1 | OCR | 13 / 12 / 28 / 41 / 40 | -4 / 55 / 102 |
| GSM8K | 2 | flips | 35 / 30 / 53 / 62 / 62 | -20 / 68 / 104 |
| GSM8K | 2 | writing | 23 / 22 / 48 / 54 / 54 | -4 / 80 / 101 |
| GSM8K | 2 | OCR | 9 / 9 / 24 / 40 / 39 | 0 / 51 / 104 |
| CSQA | 1 | flips | 32 / 26 / 56 / 86 / 85 | -10 / 46 / 100 |
| CSQA | 1 | writing | 36 / 19 / 54 / 80 / 79 | -38 / 43 / 102 |
| CSQA | 1 | OCR | 11 / 8 / 34 / 60 / 58 | -8 / 49 / 104 |
| CSQA | 2 | flips | 26 / 26 / 57 / 80 / 82 | 0 / 54 / 96 |
| CSQA | 2 | writing | 31 / 21 / 52 / 83 / 82 | -20 / 42 / 101 |
| CSQA | 2 | OCR | 8 / 2 / 27 / 58 / 58 | -14 / 38 / 100 |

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
| cell LM mean log-probability per cell | noisy if < -2.0518 | 73.5 / 72.0 | noisy if < -1.2978 | 66.1 / 65.8 |
| liblouis round-trip mismatch share | noisy if > 0.0042 | 88.7 / 88.9 | noisy if > 0.0042 | 82.6 / 82.2 |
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
| clean | 0 / 0 | 1.6 |  | 42 of 2540 | 9.7 |  | 247 of 2540 |
| 2% flips | 2374 / 2269 | 87.8 | 6.2 (147) | 4 of 166 | 76.0 | 16.1 (366) | 28 of 271 |
| 5% flips | 2538 / 2528 | 99.1 | 0.8 (20) | 0 of 2 | 96.7 | 2.9 (74) | 1 of 12 |
| 10% flips | 2539 / 2540 | 100.0 | 0.0 (0) | 0 of 1 | 99.8 | 0.2 (6) | 0 of 0 |
| 2% writing | 2327 / 2236 | 83.9 | 8.5 (198) | 2 of 213 | 72.9 | 18.4 (411) | 27 of 304 |
| 5% writing | 2533 / 2519 | 98.7 | 1.0 (26) | 0 of 7 | 95.3 | 3.9 (99) | 0 of 21 |
| 10% writing | 2540 / 2539 | 100.0 | 0.0 (1) | 0 of 0 | 99.8 | 0.2 (4) | 0 of 1 |
| 2% OCR | 2364 / 2247 | 77.4 | 17.0 (402) | 4 of 176 | 64.5 | 28.2 (634) | 24 of 293 |
| 5% OCR | 2533 / 2527 | 96.0 | 3.7 (94) | 0 of 7 | 92.4 | 7.2 (181) | 1 of 13 |
| 10% OCR | 2539 / 2540 | 99.7 | 0.2 (6) | 0 of 1 | 99.1 | 0.9 (24) | 0 of 0 |

False-positive rate on clean input: 1.6% (Grade 1) and 9.7% (Grade 2). Overall test balanced accuracy 97.2% and 91.2%, equal to dev.

### End to end (rules if judged clean, full decoder otherwise)

From the stored per-item answers; no new answering. "Oracle gate" routes by the true label.

| Gr. | Data | Input | Pipeline | Decoder | Gated | To decoder % | Gated minus pipeline | Gated minus decoder | Oracle gate |
|---|---|---|---|---|---|---|---|---|---|
| 1 | GSM8K | clean | 81.5 | 79.2 | 81.4 | 1.2 | -0.1 [-0.2, 0.0] n.s. | +2.2 [1.2, 3.3] | 81.5 |
| 1 | GSM8K | flips | 21.2 | 59.5 | 59.5 | 99.9 | +38.3 [35.3, 41.2] | +0.0 [0.0, 0.0] n.s. | 59.5 |
| 1 | GSM8K | writing | 23.5 | 56.3 | 56.3 | 100.0 | +32.8 [29.9, 35.7] | +0.0 [0.0, 0.0] n.s. | 56.3 |
| 1 | GSM8K | OCR | 26.6 | 49.4 | 49.4 | 99.8 | +22.8 [20.2, 25.6] | +0.0 [0.0, 0.0] n.s. | 49.4 |
| 1 | CSQA | clean | 68.1 | 68.0 | 68.1 | 2.1 | +0.0 [0.0, 0.0] n.s. | +0.1 [-0.4, 0.6] n.s. | 68.1 |
| 1 | CSQA | flips | 36.0 | 63.5 | 63.5 | 100.0 | +27.5 [24.1, 30.9] | +0.0 [0.0, 0.0] n.s. | 63.5 |
| 1 | CSQA | writing | 38.7 | 62.2 | 62.2 | 99.9 | +23.4 [20.1, 26.8] | +0.0 [0.0, 0.0] n.s. | 62.2 |
| 1 | CSQA | OCR | 40.2 | 56.4 | 56.4 | 99.7 | +16.1 [12.9, 19.3] | -0.1 [-0.2, 0.0] n.s. | 56.4 |
| 2 | GSM8K | clean | 80.7 | 80.0 | 80.9 | 10.8 | +0.1 [-0.4, 0.7] n.s. | +0.9 [0.0, 1.9] n.s. | 80.7 |
| 2 | GSM8K | flips | 22.9 | 59.9 | 59.9 | 99.8 | +37.0 [34.0, 40.0] | +0.0 [0.0, 0.0] n.s. | 59.9 |
| 2 | GSM8K | writing | 23.5 | 55.4 | 55.4 | 99.8 | +31.9 [29.1, 34.7] | +0.0 [0.0, 0.0] n.s. | 55.4 |
| 2 | GSM8K | OCR | 29.0 | 50.0 | 49.9 | 99.2 | +20.9 [18.1, 23.7] | -0.1 [-0.5, 0.1] n.s. | 50.0 |
| 2 | CSQA | clean | 68.1 | 68.1 | 68.1 | 8.5 | +0.0 [-0.2, 0.2] n.s. | +0.0 [-0.5, 0.5] n.s. | 68.1 |
| 2 | CSQA | flips | 36.8 | 62.7 | 62.6 | 99.8 | +25.9 [22.4, 29.3] | -0.1 [-0.2, 0.0] n.s. | 62.7 |
| 2 | CSQA | writing | 37.4 | 62.8 | 62.8 | 99.8 | +25.5 [22.1, 28.8] | +0.0 [-0.2, 0.2] n.s. | 62.8 |
| 2 | CSQA | OCR | 42.3 | 57.2 | 56.8 | 98.9 | +14.5 [11.3, 17.6] | -0.5 [-0.9, -0.2] | 57.2 |

- **Clean:** the gated system is level with the pipeline in all four cells and 2.2 points above the decoder on Grade 1 GSM8K. Grade 2 GSM8K gains 0.9 over the decoder, interval [0.0, 1.9].
- **10% noise:** identical to the decoder or 0.1 below in 11 of 12 cells. The one significant loss is Grade 2 CommonsenseQA under OCR noise, -0.5 [-0.9, -0.2]: 24 noisy questions were sent to liblouis.
- In Grade 2 the 9.7% false alarms on clean input are harmless: those questions go to the decoder, which answers them as well as the pipeline does.

The same gate in front of variant (c) gives a system with no LLM in reading at all:

| Gr. | Data | Input | Pipeline | Decoder | Gated | To decoder % | Gated minus pipeline | Gated minus decoder | Oracle gate |
|---|---|---|---|---|---|---|---|---|---|
| 1 | GSM8K | clean | 81.5 | 79.8 | 81.3 | 1.2 | -0.1 [-0.4, 0.0] n.s. | +1.6 [0.6, 2.6] | 81.5 |
| 1 | GSM8K | flips | 21.2 | 56.6 | 56.6 | 99.9 | +35.3 [32.5, 38.1] | +0.0 [0.0, 0.0] n.s. | 56.6 |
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
| 2 | CSQA | writing | 37.4 | 53.6 | 53.6 | 99.8 | +16.2 [12.8, 19.5] | +0.0 [-0.2, 0.2] n.s. | 53.6 |
| 2 | CSQA | OCR | 42.3 | 49.3 | 49.1 | 98.9 | +6.8 [3.7, 9.8] | -0.2 [-0.6, 0.0] n.s. | 49.3 |

## Not done, and what did not work

- **Gated accuracy at 2% and 5% noise was not measured.** No decoder answers exist at those rates. Detection there is in the table above: at 2% the gate sends 6% to 28% of noisy questions to liblouis, and what that costs in accuracy is unknown.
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
