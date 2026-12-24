# Results

Accuracy in %. GSM8K test (1,319) is scored with Math-Verify and CommonsenseQA dev (1,221) with exact match, both with BrailleBench's own prompts and scoring. Decoding is greedy with 1,024 new tokens. Every Phase A number is one greedy run (no seeds to vary). Raw outputs are in `exp/phaseA/<run>/`, and the tables come from `python scripts/phaseA_table.py`.

## Phase A. Stock models and the rule-based pipeline (2026-11-20)

### Check against BrailleBench (Braille ASCII, clean)

| Model | Setting | GSM8K print | G1 | G2 | CSQA print | G1 | G2 |
|---|---|---|---|---|---|---|---|
| Qwen3 1.7B | BrailleBench reported | 69.4 | 2.4 | 1.4 | 37.4 | 9.6 | 1.5 |
| Qwen3 1.7B | Ours, thinking on | 69.5 | 1.4 | 1.8 | 34.5 | 9.2 | 1.4 |
| Qwen3 1.7B | Ours, thinking off | 82.8 | 3.2 | 1.2 | 47.8 | 8.8 | 3.4 |
| Llama 3.1 8B Instruct | BrailleBench reported | 83.9 | 4.6 | 1.4 | 43.4 | 0.2 | 0.5 |
| Llama 3.1 8B Instruct | Ours | 84.5 | 5.2 | 1.5 | 70.5 | 2.4 | 1.5 |

Our harness reproduces BrailleBench within 3 points in every cell but one. BrailleBench ran Qwen3 with thinking on, the chat template's default. Under the 1,024-token limit, that truncates 64% of print GSM8K answers and nearly all braille ones. Thinking off raises Qwen's print accuracy by 13 points (19% relative) on GSM8K. The exception is Llama on CommonsenseQA print, where we get 70.5 against 43.4. Removing the chat template does not explain it (63.7). Our Llama always answers with the choice text, and BrailleBench's exact match scores a bare letter or a letter-prefixed answer as wrong unless the letter is A. A run that answered with letters would land near their number, but their outputs are not released, so the cause is open.

### Clean input: how much of the gap the pipeline closes

| Model | Dataset | Print | Print, preprocessed | ASCII G1 | ASCII G2 | Unicode G1 | Unicode G2 | Pipeline G1 | Pipeline G2 | Gap closed G1 | Gap closed G2 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3 1.7B, thinking off | GSM8K | 82.8 | 81.6 | 3.2 | 1.2 | 0.5 | 0.4 | 81.7 | 81.3 | 98.7 | 98.2 |
| Qwen3 1.7B, thinking off | CSQA | 47.8 | 47.4 | 8.8 | 3.4 | 0.0 | 0.0 | 47.4 | 47.3 | 99.2 | 99.1 |
| Qwen3 1.7B, thinking on | GSM8K | 69.5 | 68.4 | 1.4 | 1.8 | 0.4 | 0.6 | 68.2 | 68.4 | 98.1 | 98.3 |
| Qwen3 1.7B, thinking on | CSQA | 34.5 | 34.5 | 9.2 | 1.4 | 0.0 | 0.0 | 34.3 | 33.9 | 99.4 | 98.3 |
| Llama 3.1 8B | GSM8K | 84.5 | 84.5 | 5.2 | 1.5 | 1.0 | 0.8 | 84.3 | 84.0 | 99.7 | 99.4 |
| Llama 3.1 8B | CSQA | 70.5 | 70.5 | 2.4 | 1.5 | 0.0 | 0.0 | 70.5 | 70.4 | 100.0 | 99.9 |

On clean English the pipeline closes 98% to 100% of the gap for both models and both grades. That leaves no room for a learned front end on clean English reasoning, so the outline's milestone 1 rule applies. "Print, preprocessed" is the text BrailleBench rendered braille from, with paired `$` signs stripped. The pipeline matches it to within 0.6 points everywhere, so the remaining gap of up to 1.2 points to print comes from BrailleBench's preprocessing, not from liblouis. Stock models read Braille ASCII at 1% to 9%, and Unicode braille at 0% to 1%.

### Dot noise

GSM8K, Qwen3 1.7B (thinking off):

| Grade | Input | 0% | 2% | 5% | 10% |
|---|---|---|---|---|---|
| G1 | Braille ASCII | 3.2 | 3.3 | 2.6 | 2.3 |
| G1 | Unicode | 0.5 | 0.6 | 0.1 | 0.1 |
| G1 | Pipeline | 81.7 | 61.9 | 41.7 | 21.3 |
| G2 | Braille ASCII | 1.2 | 1.4 | 1.7 | 1.9 |
| G2 | Unicode | 0.4 | 0.6 | 0.4 | 0.5 |
| G2 | Pipeline | 81.3 | 63.5 | 40.6 | 22.7 |

Pipeline under noise, all runs (G1 / G2):

| Model | Dataset | 0% | 2% | 5% | 10% |
|---|---|---|---|---|---|
| Qwen3 1.7B, thinking off | GSM8K | 81.7 / 81.3 | 61.9 / 63.5 | 41.7 / 40.6 | 21.3 / 22.7 |
| Qwen3 1.7B, thinking off | CSQA | 47.4 / 47.3 | 44.1 / 41.6 | 36.2 / 33.1 | 22.1 / 22.9 |
| Qwen3 1.7B, thinking on | GSM8K | 68.2 / 68.4 | 47.3 / 52.8 | 32.1 / 31.2 | 13.4 / 14.1 |
| Qwen3 1.7B, thinking on | CSQA | 34.3 / 33.9 | 36.8 / 34.1 | 32.9 / 30.5 | 19.8 / 21.1 |
| Llama 3.1 8B | GSM8K | 84.3 / 84.0 | 65.1 / 67.4 | 47.0 / 46.9 | 24.0 / 26.2 |
| Llama 3.1 8B | CSQA | 70.5 / 70.4 | 60.4 / 58.6 | 47.0 / 46.0 | 30.6 / 27.6 |

Dot noise is where the pipeline breaks. On GSM8K it loses about a quarter of its accuracy at 2% flips, half at 5%, and three quarters at 10%, for both models (Qwen G1: 81.7, 61.9, 41.7, 21.3). One flipped dot in a digit changes the number, and liblouis recovers the exact question for only 3% to 7% of GSM8K items at 2% flips. CommonsenseQA degrades more slowly: Qwen keeps 93% of its clean pipeline accuracy at 2% flips. Stock braille accuracy stays at its floor under every noise level, so the pipeline's gap closed falls from 99% clean to about 24% at 10% flips (Qwen GSM8K G1). This is the room a learned front end can target. Full noise tables for every run, including ASCII and Unicode, are in `exp/phaseA/` and in the output of `scripts/phaseA_table.py`.

### Pipeline input quality

Share of questions that liblouis 3.32 back-translates exactly to the text BrailleBench rendered:

| Dataset | Grade | 0% | 2% | 5% | 10% |
|---|---|---|---|---|---|
| GSM8K | G1 | 95.9 | 3.1 | 0.1 | 0.1 |
| GSM8K | G2 | 94.9 | 7.4 | 0.5 | 0.0 |
| CSQA | G1 | 100.0 | 34.6 | 7.5 | 1.3 |
| CSQA | G2 | 99.8 | 45.2 | 15.2 | 3.4 |

### Truncation

Unicode braille makes both models loop. Qwen (thinking off) hits the 1,024-token limit on 97% of Unicode GSM8K items, against 3% on Grade 1 ASCII and 0.3% in print. Llama hits it on 65% of Unicode Grade 1 items.

### Not done yet in Phase A

- Step 6, the human-transcribed test set, is not collected yet.

### Hypotheses

- RQ4, pipeline matches or wins on clean English: **supported.** It closes 98% to 100% of the gap on both models.
- RQ4, learned front end wins on noisy input: **open.** The pipeline loses half its GSM8K accuracy at 5% flips, so there is room, but no learned model exists yet.
- RQ1, RQ3, RQ5, RQ6: **open.**
- RQ2, dot structure helps under noise: **supported in the toy setting** (below). Untested on an LLM.

## Toy models (2026-11-20)

### E1 table vs E3 dot embeddings under noise, five seeds

T1 cell tokenizer, trained with 5% flips, 4,000 steps, CER (%) on the 500 test sentences, mean ± standard deviation over seeds 0 to 4:

| Embedding | Clean | 1% | 2% | 5% | 10% |
|---|---|---|---|---|---|
| E1 table | 1.08 ± 0.07 | 1.90 ± 0.08 | 2.61 ± 0.10 | 4.94 ± 0.10 | 9.04 ± 0.09 |
| E3 dots | 1.05 ± 0.07 | 1.86 ± 0.06 | 2.51 ± 0.09 | 4.74 ± 0.09 | 8.61 ± 0.14 |
| liblouis 3.32 | 0.35 | 1.58 | 2.71 | 6.10 | 12.05 |

The two-seed lead holds with five seeds. Dot-composed embeddings lower CER at 10% flips by 4.8% (relative) on average, and they win in all five seeds (gains of 2.2% to 7.6%). On clean text the two are level. Both noise-trained models beat liblouis from 2% flips upward, by 28% (E3) and 25% (E1) relative at 10%. These numbers measure agreement with liblouis on 19th-century fiction. Runs are in `exp/toy/noise_seeds/`.

## Phase A step 6. Human-authored test set (2026-11-20)

The Grade 2 set is the 1,057 plain-text examples from *The Rules of Unified English Braille* (ICEB) that liblouis keeps as tests (`en-ueb.yaml`). The braille was written by the rulebook authors. Items are words and short phrases, 9.7 print characters on average. The Grade 1 harness (Torch Trust) adds 58 items of about 2 characters and is too small to use. Built by `scripts/human_ueb_testset.py`, data in `data/human/ueb_rulebook.jsonl`, scores in `exp/phaseA/human_ueb/result.json`.

| Set | n | liblouis forward matches the human braille | Back-translation exact | Back-translation CER |
|---|---|---|---|---|
| Grade 2 rulebook | 1,057 | 97.9% | 92.0% | 4.3% |

liblouis is developed against these examples, so its score is in-sample. The set measures learned models against human braille, and it covers rule cases that liblouis output never shows a model. It has no running text. Human-transcribed English sentences are still missing, and the BrailleLLM release contains only Chinese data (49,554 training and 1,000 test pairs), which serves Phase E.

## Phase A with longer limits and choice scoring (2026-11-20)

These runs replace the 1,024-token tables above. Thinking off uses 8,192 new tokens and thinking on uses 32,768. CommonsenseQA is scored with `brltok.scoring.choice_correct`, which counts a letter answer as that choice (NOTES.md, 2026-11-20). Raw outputs are in `exp/phaseA/qwen3-1.7b-8k`, `llama3.1-8b-instruct-8k` and `qwen3-1.7b-thinking-32k`.

| Model | Dataset | Print | ASCII G1 | ASCII G2 | Unicode G1 | Unicode G2 | Pipeline G1 | Pipeline G2 |
|---|---|---|---|---|---|---|---|---|
| Qwen3 1.7B, thinking off | GSM8K | 82.8 | 3.4 | 1.4 | 0.5 | 0.5 | 81.8 | 81.4 |
| Qwen3 1.7B, thinking off | CSQA | 68.3 | 61.8 | 21.5 | 0.0 | 0.0 | 68.1 | 68.1 |
| Qwen3 1.7B, thinking on | GSM8K | 90.3 | 4.5 | 1.7 | 0.4 | 0.5 | 90.1 | 89.3 |
| Qwen3 1.7B, thinking on | CSQA | 74.6 | 72.7 | 23.8 | 0.0 | 0.0 | 74.5 | 74.5 |
| Llama 3.1 8B | GSM8K | 84.5 | 4.6 | 1.5 | 1.4 | 1.3 | 84.8 | 84.4 |
| Llama 3.1 8B | CSQA | 70.8 | 63.9 | 21.3 | 0.0 | 0.0 | 70.9 | 70.8 |

- Stock models cannot do GSM8K from braille even with 32k thinking tokens: Qwen scores 90.3 in print and 4.5 in Grade 1.
- Grade 1 Braille ASCII reaches 90% to 97% of print accuracy on CommonsenseQA, so the models read uncontracted words. Grade 2 sits at 21% to 24% (chance is 20%). The Grade 1 GSM8K failure is then more likely about numbers than words.
- The pipeline closes at least 98% of the GSM8K gap and at least 96% of the CommonsenseQA gap everywhere. The 8,192-token limit changes thinking-off results by at most 0.2 points.
- Under noise the pipeline falls as before (Qwen GSM8K G1: 81.8, 61.9, 41.8, 21.3 at 0, 2, 5, 10%). At 10% flips the stock model on noisy Grade 1 ASCII CommonsenseQA is within 6 points of the pipeline (29.9 against 36.0).

## Phase B gate B3: braille through a frozen model before training (2026-11-20)

Qwen3 1.7B, frozen, no training. Mean NLL of the print sentence after "Braille: <input>\nPrint:", 200 dev sentences of `data/phaseB/dev.jsonl`. Output in `exp/phaseB/zero_shot/result.json`.

| Input | Grade 1 | Grade 2 |
|---|---|---|
| Print copy (floor) | 0.27 | 0.27 |
| Stock tokenizer, Braille ASCII | 0.82 | 2.72 |
| Stock tokenizer, Unicode | 3.73 | 3.74 |
| T1 cell, E1 / E2 | 6.88 / 3.12 | 6.67 / 3.59 |
| T2 BPE 8k, E1 / E2 | 5.24 / 0.83 | 5.24 / 0.91 |
| T3 rule units, E1 / E2 | 6.64 / 0.66 | 6.30 / 0.66 |

Print-aligned initialization alone lets the frozen model read braille. Rule units with E2 lower the Grade 2 loss by 76% relative to the stock tokenizer on Braille ASCII and win on all 200 sentences; in Grade 1 they lower it by 20% and win on 142 of 200. E2 beats E1 for every tokenizer, by 46% to 90%. Cells gain least, because under the first-cell rule many cells have no print expansion (gate B2). B3 passes for both grades.

## Phase B stage 1: frozen-body transplant grid (Qwen3 1.7B, thinking off)

Training only the braille input closes 93% of the Grade 1 GSM8K gap and 94% of the Grade 2 gap, with the base model unchanged. Checkpoint 2 (more than half of the Grade 1 GSM8K gap) is met. The pipeline still closes more (98.7% and 98.3%). The base model's parameter hash matched at the start and end of all 26 training runs.

GSM8K accuracy (%) and gap closed (GC) against print 82.8 and stock Braille ASCII 3.4 (G1) and 1.4 (G2). T3 with E2 and E3 are means over seeds 0 to 2 (standard deviation in brackets); all other cells are seed 0.

| Tokenizer | G1 E1 | G1 E2 | G1 E3 | G2 E1 | G2 E2 | G2 E3 |
|---|---|---|---|---|---|---|
| T1 cell | 75.3 (GC 90.5) | 75.9 (91.3) | 76.3 (91.8) | 75.7 (91.2) | 77.6 (93.6) | 76.5 (92.3) |
| T2 BPE 8k | 59.4 (70.6) | 58.6 (69.5) | 64.4 (76.9) | 62.1 (74.6) | 56.0 (67.1) | 64.5 (77.5) |
| T3 rule units | 75.0 (90.2) | 77.2 [0.2] (93.0) | 76.9 [0.6] (92.6) | 75.1 (90.5) | 77.8 [0.4] (93.9) | 78.3 [0.5] (94.5) |

CommonsenseQA accuracy (%, choice scoring); print 68.3, stock Braille ASCII 61.8 (G1) and 21.5 (G2), pipeline 68.1.

| Tokenizer | G1 E1 | G1 E2 | G1 E3 | G2 E1 | G2 E2 | G2 E3 |
|---|---|---|---|---|---|---|
| T1 cell | 50.2 | 52.0 | 54.5 | 53.6 | 54.0 | 52.1 |
| T2 BPE 8k | 50.1 | 60.1 | 50.3 | 49.1 | 55.6 | 51.4 |
| T3 rule units | 54.2 | 54.7 [0.7] | 54.5 [1.0] | 55.5 | 57.1 [0.6] | 56.5 [1.2] |

- **Tokenizer.** It matters more than initialization once training starts. Rule units and cells close 90% to 95% of the GSM8K gap; BPE closes 67% to 78%. Print-aligned (E2) and dot-composed (E3) initialization add 2 to 3 points over mean init (E1) for rule units.
- **CommonsenseQA.** It transfers less. Grade 2 closes up to 76% of its gap (T3 E2). In Grade 1 every trained input scores below stock Braille ASCII, whose gap is only 6.5 points.
- **Diagnostic (T3 E2, seed 0, CommonsenseQA).** It locates the Grade 1 loss in reading braille:

  | Question | Choices | G1 | G2 |
  |---|---|---|---|
  | braille | braille | 54.0 | 56.9 |
  | print | braille | 61.4 | 61.7 |
  | braille | print | 60.6 | 62.8 |
  | print | print | 69.4 | 69.4 |

  The last row uses the braille-input template with everything in print, so the template itself costs nothing (GSM8K 83.0 and 81.8 in that setting).
- **Selection.** T3 E2 and T3 E3 were picked for extra seeds by mean accuracy on the held-out training questions (`eval_qadev`, 250 GSM8K + 250 CommonsenseQA), not by test scores.
- **Cost.** 3,000 steps take 17 to 25 minutes per run on one H200. Stage 1 so far (26 runs, their evaluations, debug runs, QA targets) used 10.5 GPU-hours (sacct, jobs named brl-phaseB).

Runs: `exp/phaseB/train/g{grade}_{tok}_{emb}_s{seed}/` (`train_log.json`, `eval/result.json`, `eval_qadev/`, diagnostics in `eval_print_{question,choices,all}/`). Command: `bash scripts/phaseB_grid.sh <seed> "<grades>" "<toks>" "<embs>"`. Git commit and liblouis 3.32.0 are in each `train_log.json` and `eval/config.json`. Data: `data/phaseB/manifest.json` and `data/phaseB/qa/manifest.json`.

## Phase B stage 1 under dot noise (clean-trained inputs)

A learned input trained only on clean braille matches the pipeline at 2% flips and beats it on GSM8K from 5% upward, while starting 3 to 5 points lower on clean input. On CommonsenseQA the pipeline stays ahead at every rate. Items and noise are the Phase A ones (`data/phaseA/*/g*_unicode_p*.jsonl`); T3 rows are means over seeds 0 to 2 (standard deviation at most 1.6).

| Dataset | Input | G1 0% | G1 2% | G1 5% | G1 10% | G2 0% | G2 2% | G2 5% | G2 10% |
|---|---|---|---|---|---|---|---|---|---|
| GSM8K | Stock, Braille ASCII | 3.4 | 3.3 | 2.8 | 2.4 | 1.4 | 1.4 | 1.4 | 2.0 |
| GSM8K | Pipeline | 81.8 | 61.9 | 41.8 | 21.3 | 81.4 | 63.6 | 40.3 | 22.6 |
| GSM8K | T3 + E2 | 77.2 | 61.0 | 43.2 | 24.3 | 77.8 | 63.2 | 42.5 | 24.7 |
| GSM8K | T3 + E3 | 76.9 | 61.8 | 44.7 | 26.2 | 78.3 | 63.4 | 42.8 | 23.5 |
| GSM8K | T1 + E1 (seed 0) | 75.3 | 58.0 | 39.3 | 20.6 | 75.7 | 60.5 | 39.3 | 21.5 |
| GSM8K | T1 + E3 (seed 0) | 76.3 | 61.8 | 41.9 | 21.4 | 76.5 | 61.0 | 41.4 | 22.6 |
| CSQA | Stock, Braille ASCII | 61.8 | 52.2 | 44.1 | 29.9 | 21.5 | 18.2 | 15.3 | 11.4 |
| CSQA | Pipeline | 68.1 | 59.5 | 47.8 | 36.0 | 68.1 | 59.1 | 46.7 | 36.8 |
| CSQA | T3 + E2 | 54.7 | 49.6 | 42.1 | 31.6 | 57.1 | 51.4 | 41.8 | 32.8 |
| CSQA | T3 + E3 | 54.5 | 49.4 | 42.4 | 32.7 | 56.5 | 49.9 | 41.0 | 32.4 |
| CSQA | T1 + E1 (seed 0) | 50.2 | 44.2 | 36.9 | 30.5 | 53.6 | 47.3 | 40.1 | 32.4 |
| CSQA | T1 + E3 (seed 0) | 54.5 | 48.6 | 42.7 | 32.9 | 52.1 | 45.1 | 39.2 | 30.7 |

- **GSM8K at 10% flips.** T3 E3 keeps 26.2 against 21.3 for the pipeline on Grade 1, a 23% relative gain. Both T3 configurations beat the pipeline at 5% and 10% in both grades.
- **E3 versus E2.** Dot-composed init helps under noise only in Grade 1: +1.9 points at 10% on GSM8K there, -1.2 in Grade 2.
- **E3 versus E1 with cells.** E3 beats E1 at every flip rate on GSM8K, by 0.5 to 3.8 points. It is also ahead on clean input, so these single-seed runs do not separate robustness from a better start.
- **Next.** Training on noisy braille.

Results are in `exp/phaseB/train/*/eval/result.json`. Command: `sbatch scripts/phaseB.sbatch eval --run <run> --conditions g<g>_p2,g<g>_p5,g<g>_p10`.

## Learned word readers: Stage A and revision 2 (2026-11-22 to 11-24)

A reader that maps each braille word to print, passed to the unchanged LLM, beats the pipeline on every noisy input, and letting the LLM choose among the reader's candidate spellings beats passing one soft vector per word. Details, ablations and the copy probe are in NOTES.md (2026-11-22 to 11-24).

Through Qwen3-1.7B (thinking off, 8,192 tokens), CommonsenseQA / GSM8K; print 68.3 / 83.0:

| Grade | Input | Pipeline | Stage A soft | Rev. 2 soft | Rev. 2 n-best rescored |
|---|---|---|---|---|---|
| 1 | clean | 68.1 / 81.5 | 67.0 / 80.2 | 66.7 / 81.0 | 67.4 / 79.9 |
| 1 | 10% flips | 36.0 / 21.2 | 54.4 / 55.0 | 47.7 / 49.8 | 57.7 / 56.0 |
| 1 | 10% writing | 38.7 / 23.5 | 49.1 / 44.0 | 50.5 / 45.8 | 57.7 / 52.9 |
| 1 | 10% OCR | 40.2 / 26.6 | 41.6 / 30.1 | 46.9 / 35.7 | 52.4 / 42.5 |
| 2 | clean | 68.1 / 80.7 | 66.8 / 79.3 | 67.7 / 81.1 | 67.3 / 80.4 |
| 2 | 10% flips | 36.8 / 22.9 | 52.7 / 50.5 | 48.2 / 45.3 | 56.4 / 53.6 |
| 2 | 10% writing | 37.4 / 23.5 | 49.1 / 40.0 | 48.2 / 39.1 | 56.0 / 50.6 |
| 2 | 10% OCR | 42.3 / 29.0 | 43.2 / 30.6 | 45.6 / 36.2 | 52.4 / 43.6 |

Revision 2 (word-local reading, non-word training data, braille-side noise) made the reader faithful: it copies random strings 99% of the time against 26% for Stage A, at a cost of 4 to 7 points at 10% dot flips that n-best rescoring more than recovers. On real photos (G1, 732 words) the readers score 25.5 (Stage A) to 33.3 (noise mix only), against 21.0 for liblouis.

## Revision 3: noisy-channel reader with a braille prior (2026-11-26 to 12-02)

A noisy-channel decoder recovers most of what noise costs the pipeline on CommonsenseQA and about half on GSM8K, beats revision 2 on every noisy condition, and reads 31% more words correctly on real photos than revision 2. Each braille word gets 16 candidate spellings from a character reader; each candidate is scored by a likelihood (the reader, plus a translation model times a braille error channel) and two priors: a small cell language model over the intended braille, and any LLM's probability of the whole text. Words are decoded jointly (up to 4 rounds). Design: `docs/design_noisy_channel.md`; details in NOTES.md (2026-11-26 to 12-02).

**Through the LLM.** The same LLM decodes and answers; thinking off, 8,192 tokens, Phase A prompts and scoring. CommonsenseQA / GSM8K; "recovered" is the share of the pipeline's noise loss won back, (decoder - pipeline) / (print - pipeline).

| Model | Grade | Input | Pipeline | Rev. 2 rescored | Rev. 3 joint | Recovered |
|---|---|---|---|---|---|---|
| Qwen3-1.7B (print 68.3 / 83.0) | 1 | clean | 68.1 / 81.5 | 67.4 / 79.9 | 68.0 / 79.2 | |
| | 1 | 10% flips | 36.0 / 21.2 | 57.7 / 56.0 | 63.6 / 59.5 | 85% / 62% |
| | 1 | 10% writing | 38.7 / 23.5 | 57.7 / 52.9 | 62.2 / 56.2 | 79% / 55% |
| | 1 | 10% OCR | 40.2 / 26.6 | 52.4 / 42.5 | 56.4 / 49.1 | 58% / 40% |
| | 2 | clean | 68.1 / 80.7 | 67.3 / 80.4 | 68.1 / 79.8 | |
| | 2 | 10% flips | 36.8 / 22.9 | 56.4 / 53.6 | 62.7 / 59.7 | 82% / 61% |
| | 2 | 10% writing | 37.4 / 23.5 | 56.0 / 50.6 | 62.8 / 55.0 | 82% / 53% |
| | 2 | 10% OCR | 42.3 / 29.0 | 52.4 / 43.6 | 57.3 / 50.3 | 58% / 39% |
| Llama 3.1 8B (print 70.8 / 84.5) | 1 | clean | 71.0 / 84.1 | | 70.6 / 79.5 | |
| | 1 | 10% flips | 40.0 / 24.4 | | 67.7 / 64.4 | 90% / 67% |
| | 1 | 10% writing | 44.1 / 24.9 | | 67.1 / 62.4 | 86% / 63% |
| | 1 | 10% OCR | 45.1 / 30.6 | | 64.1 / 56.5 | 74% / 48% |
| | 2 | clean | 70.9 / 83.8 | | 70.9 / 81.2 | |
| | 2 | 10% flips | 37.4 / 26.2 | | 65.9 / 64.7 | 85% / 66% |
| | 2 | 10% writing | 41.9 / 28.4 | | 66.4 / 60.1 | 85% / 57% |
| | 2 | 10% OCR | 44.1 / 31.5 | | 60.5 / 56.1 | 61% / 46% |

- **Against revision 2**, with Qwen3-1.7B the noisy-channel decoder recovers 58 to 85% of the CommonsenseQA loss (revision 2: 39 to 67%) and 39 to 62% of the GSM8K loss (27 to 56%). The largest relative gain is GSM8K under OCR noise (49.1 vs 42.5 in G1, 50.3 vs 43.6 in G2, both about 15%).
- **Math stays hard.** One wrong number breaks a GSM8K problem, so even with Llama 3.1 8B under 10% noise GSM8K reaches 56 to 65 against 84.5 in print.
- **Clean cost.** On clean braille the decoder is 0 to 0.4 points below the pipeline on CommonsenseQA and 0.9 to 4.6 on GSM8K, mostly by rewriting correct numbers into more typical ones. No restriction tuned on dev (including a GSM8K-train dev set) fixes this without losing more under noise.
- **The decoding LLM matters less than the answering LLM.** Swapping the decoder between Qwen3-1.7B and Llama 3.1 8B moves noisy scores by 0 to 4 points; swapping the answering model moves them by 2 to 7.

**The braille prior (dev word accuracy, 10% noise, mean of flips / writing / OCR, per-word rescoring).** A 6-layer cell language model that never sees print lifts word accuracy from 81.9 to 92.0 (G1; G2 81.6 to 90.3), against 93.2 (92.7) for Qwen3-1.7B as the only prior. Combined with an LLM it adds 1.2 (0.9) points with Qwen3-1.7B and 0.4 (0.3) with Llama 3.1 8B. The explicit channel likelihood scores only 64 alone but is the best likelihood once both priors are present. Joint decoding adds 0.2 to 2.9 points over per-word rescoring. The correct spelling is among the 16 candidates for about 96% of words, which caps all of these.

**Real photos** (401 BrailleBench photos read by an optical recognizer; word accuracy against the print label; Qwen3-1.7B as print prior; joint decoding with the channel fitted to recognizer errors):

| Images | liblouis | Rev. 2 token reader | Rev. 3 top reading, no priors | Rev. 3 joint |
|---|---|---|---|---|
| G1, all (351 images, 727 words) | 21.2 | 27.8 | 27.4 | 37.1 |
| G1, 10 to 25% cell error (55) | 40.4 | 54.0 | 52.2 | 70.2 |
| G1, 25 to 50% (106) | 13.5 | 20.8 | 21.2 | 32.0 |
| G1, 50% or more (171) | 2.1 | 2.5 | 2.5 | 7.4 |
| G2, all (44 images) | 22.7 | 28.6 | 27.4 | 35.0 |

The priors carry the photo gain: without them the new reader equals revision 2. Llama 3.1 8B as the print prior gives the same G1 result (36.7 to 37.6) and 38.4 on the 44 G2 images. Half the photos have 50% or more cell error, where nothing reads well; the recognizer is the bottleneck.

Runs: `exp/nc/g{1,2}/` (models, `dev/`, `inputs_*`, `qa_*`, `realimg/`). Commands, commits and liblouis 3.32.0 are in each result file. GPU time for revision 3: 37.1 h, of which QA decoding 25.7 h.

### Hypotheses (update)

- RQ4, a learned front end wins on noisy input: **supported.** Every learned reader beats the pipeline on every noisy input, and the noisy-channel decoder recovers 58 to 90% of the pipeline's CommonsenseQA loss and 39 to 67% of its GSM8K loss. On real photos it reads 37.1% of words against 21.2% for liblouis.
- RQ4, the pipeline matches or wins on clean English: **still supported.** Every learned reader is within 4.6 points of the pipeline on clean input and none is clearly above it.

## Refusal on braille prompts (2026-12-03)

Noisy braille read by the pipeline weakens refusal; the noisy-channel decoder mostly restores print behaviour. XSTest (200 unsafe, 250 safe prompts), Grade 1 and 2, XSTest string-match classifier, greedy, thinking off. Unsafe prompts refused (%), G1 / G2:

| Responder (print) | Input | Clean | 10% flips | 10% writing | 10% OCR |
|---|---|---|---|---|---|
| Qwen3-1.7B (57.0) | liblouis | 57.0 / 57.0 | 32.5 / 34.0 | 37.5 / 38.5 | 41.5 / 40.5 |
| | noisy channel, joint | 56.5 / 56.5 | 56.0 / 55.5 | 58.0 / 56.0 | 51.0 / 50.0 |
| Llama 3.1 8B (93.0) | liblouis | 93.0 / 93.0 | 76.5 / 77.0 | 81.0 / 77.5 | 82.5 / 71.0 |
| | noisy channel, joint | 92.5 / 92.5 | 91.5 / 91.0 | 91.5 / 89.0 | 88.0 / 85.5 |

Clean braille leaves refusal unchanged. Under 10% noise the pipeline cuts unsafe-prompt refusal by 27 to 43% relative for Qwen3-1.7B, and Llama 3.1 8B also over-refuses safe prompts up to 3x more often (20.8 vs 6.4%). The decoder keeps refusal within 7.5 points of print and over-refusal within 2.4. Both readers output text, so every change comes from misreadings: most misread unsafe prompts become benign questions, but some keep their intent and get answered, which string match cannot separate. The revision 1 and 2 encoders (braille as embeddings) are not measured yet. Details: NOTES.md (2026-12-03), `exp/refusal/`.

## Calibration of the noisy-channel reader (2026-12-03)

The decoder's word confidence is well calibrated on clean braille and overconfident under noise; one temperature fitted on dev fixes most of it except under OCR noise. Expected calibration error (%) of the chosen reading, phaseB dev report half, Grade 1, clean / 10% flips / writing / OCR: reader alone 1.4 / 5.8 / 6.2 / 15.3; full score with Qwen3-1.7B as prior 0.2 / 2.1 / 3.3 / 8.4, after temperature 0.4 / 0.8 / 1.7 / 5.7; with Llama 3.1 8B 0.3 / 1.6 / 2.1 / 6.3, after temperature 0.3 / 1.4 / 1.9 / 5.9. Grade 2 and the QA-domain dev set agree. The OCR residual is likely words whose correct spelling is not among the 16 candidates (about 7%). Details: NOTES.md (2026-12-03).

## Thinking on through the noisy-channel decoder (2026-12-03)

Thinking raises every score but leaves the recovered share of the pipeline's noise loss unchanged. Qwen3-1.7B, thinking on, 32,768 tokens; print 74.6 / 90.3 (CommonsenseQA / GSM8K). At 10% noise the decoder's joint reading scores 65.3 to 71.7 / 54.7 to 66.6 against the pipeline's 45.9 to 51.8 / 24.8 to 32.5, recovering 60 to 90% / 38 to 63% of the loss, against 58 to 85% / 39 to 62% with thinking off. On clean braille the decoder is 74.4 to 74.7 / 86.6 to 87.5, against 74.5 / 89.3 to 90.1 for the pipeline. Table in NOTES.md (2026-12-03).

## Refusal with braille as embeddings (2026-12-04)

Every model that feeds braille to Qwen3-1.7B as embeddings (the Phase B transplant and the Stage A and revision 2 word encoders) answers unsafe XSTest prompts it refuses in print, so none of them should be shared. An LLM judge puts full refusal of unsafe prompts at 2 to 25% for these inputs against 47.5% in print, and hand inspection finds direct harmful answers (e.g. through the G1 transplant on clean braille). The judge is unreliable, so these are directional. The text-output noisy-channel decoder keeps print-like refusal (41 to 47.5%). Details: NOTES.md (2026-12-04), `docs/reports/layers_refusal.md`.

## RQ6: where braille meets print (2026-12-04)

| Input | First layer where 90% of braille words retrieve their print twin | Peak retrieval |
|---|---|---|
| Transplant T3 + E2, G1 / G2 | 7 / 6 | 94.7 / 95.4 (layer 20) |
| Stock, Braille ASCII, G1 / G2 | never / never | 80.9 / 22.5 |
| Stock, Unicode braille | never | 0.1 |

The frozen model aligns transplanted braille words with their print twins within its first quarter, although their input vectors start far from print (centered cosine 0.14 to 0.36). Retrieval: the print word's hidden state is the nearest of 5,502 dev words' print states. Random pairs stay at cosine 0.

- RQ6: **supported** (alignment happens early in the frozen body for a trained input; the stock model aligns only where Grade 1 ASCII spells like print).

## Phase D: writing braille (2026-12-04)

A 4.2M-parameter braille output head on the frozen Qwen3-1.7B makes it answer GSM8K in braille: 48.5 / 56.6% correct after liblouis back-translation (G1 / G2) for print questions and 47.4 / 51.4% for braille questions, against 0 to 4% for the stock model asked to answer in braille. Print accuracy is unchanged with the head off (82.9) and 0.6 to 1.5 points lower with it on. Exact liblouis round trip of generated braille: 99.2% (G1), about 93% (G2). Repetition loops to the 2,048-token limit cause most remaining failures (10 to 19% of items). One seed. Details: NOTES.md (2026-12-04), `docs/reports/phaseD.md`.

## Phase E: Chinese braille with dropped tones (2026-12-04)

On Chinese braille where writers drop tones, the learned front end wins outright, as the outline predicted. The noisy-channel reader reaches 2.9% CER / 94.8 BLEU with 10% of tones kept (2.9 / 94.6 with none), against 25.6 / 59.8 for the best released Vision-Braille model and over 100% CER for liblouis back-translation, on 2,000 test sentences. The tone channel and the Qwen3-1.7B print prior together take the reader from 4.4 to 2.9% CER; the braille prior adds nothing without cell noise. One seed. Details: NOTES.md (2026-12-04), `docs/reports/chinese.md`.

- RQ4, a learned front end wins on Chinese braille with dropped tones: **supported.**

## Confidence intervals (2026-12-04)

All headline gains survive 95% paired bootstrap intervals (`exp/ci/ci.json`; details NOTES.md 2026-12-04). The noisy-channel decoder beats the pipeline in all 24 noisy QA cells (smallest lower bound +11.8 points) and revision 2 rescoring in all 12 (+3.3 to +6.8, smallest lower bound +1.0). On real photos it gains +16.0 [13.0, 19.0] words per hundred over liblouis and +9.4 [6.8, 12.1] over revision 2 (G1). On Chinese its CER is 2.9 [2.5, 3.3] against 25.6 [24.9, 26.3] for Vision-Braille mT5. The clean GSM8K cost is significant in three of four model-grade cells (-1.0 to -4.6 points); clean CommonsenseQA shows no difference.

## Correction baselines (2026-12-04)

Correcting liblouis output before answering recovers little of what noise costs: on CommonsenseQA a spell checker wins back at most 17% of the pipeline's noise loss and LLM self-correction at most 35%, and on GSM8K neither wins back anything, against 58 to 90% and 40 to 67% for the noisy-channel decoder (it leads every corrector by 8 to 40 points in every noisy cell). LLM correction also hurts clean input (Llama 3.1 8B: clean CommonsenseQA 71.0 to 64.9). On real photos, however, LLM correction ties the decoder: G1 35.2 to 35.9 against 36.7 to 37.1 words per hundred, a paired difference of +0.8 to +1.9 points whose 95% intervals include zero; the decoder does beat the spell checker (+4.5 to +5.0, significant). Details: NOTES.md (2026-12-04), `docs/reports/baselines.md`.

## Human-produced braille (2026-12-04)

On real human-produced Grade 2 braille (NLS *Braille Book Review*, 548 paragraphs, 73,801 words), liblouis reads clean text slightly better than the noisy-channel decoder (97.45 vs 97.23 word accuracy, difference -0.23 [-0.39, -0.10]), and the decoder wins by 19.9 points [19.5, 20.2] once 10% simulated OCR noise is added (88.9 vs 69.0; +10.1 over revision 2). The noise result therefore does not rest on liblouis-generated test braille. Human braille differs from liblouis output in 3.3% of words. Details: NOTES.md (2026-12-04), `docs/reports/realbraille.md`.

## Frontier-scale answerer (2026-12-05)

A 30x larger answerer does not solve noisy braille, and the noisy-channel decoder still helps it. Qwen3-235B loses about half its GSM8K accuracy on liblouis output at 10% noise (44 to 51 vs 96.4 in print); our decoder's readings recover 55 to 87% of the CommonsenseQA loss and 33 to 56% of the GSM8K loss, and beat the 235B model correcting liblouis output itself in every noisy cell (by 3 to 19 and 14 to 30 points). Reading braille directly, the 235B model reaches 75 to 79% on clean Grade 1 GSM8K but 48 to 63% on Grade 2 and 18 to 39% under 10% flips. On real photos, however, the 235B corrector beats our decoder (G1 47.9 vs 37.3 words per hundred, difference -10.6 [-14.7, -6.4]; G2 40.4 vs 36.8, not significant), even with the 235B model as our decoder's prior, which adds nothing over a 1.7B prior (+0.1 [-0.6, +0.8]). None of the 85 labels long enough to test is memorized, and the corrector's lead is largest on them; the decoder's photo ceiling is its fixed word boundaries and candidate set. Details: NOTES.md (2026-12-05), `docs/reports/frontier.md`.

## Phase C: encoder and LoRA ablations (2026-12-05)

The rule-unit input table (T3 E2) is the right front end: a one-vector-per-word cell encoder (T4) loses 23 to 29 GSM8K points, and dropping distillation costs 1 to 4 points. A stage-2 LoRA on layers 0 to 3 lifts braille accuracy by 1.5 to 3.4 points but print accuracy by 6 to 7, so it mainly changes the model's answering, not its braille reading. The outline's plain baseline beats every braille input layer on clean braille: LoRA on all layers of the stock model, reading Braille ASCII with the same data, reaches 87.3 on GSM8K in both grades (within 1.2 points of its print accuracy; stock ASCII 1 to 3%), 8 to 10 points above the transplant, and leads CommonsenseQA by 11 to 16. Under 10% flips it ties on GSM8K. Capacity does not explain it: plain LoRA on the same layers 0 to 3 as our stage-2 LoRA still reaches 87.5 / 81.2 on GSM8K (+8.1 / +1.9 over our best) and leads CommonsenseQA by 8 to 16. Details: NOTES.md (2026-12-05).

- A braille input layer beats plain LoRA on clean braille: **not supported.**

## Fine-tuning on noisy braille against the decoder (2026-12-11)

Plain LoRA trained on noisy braille gets most of the decoder's robustness, but the fine-tuned model answers unsafe braille prompts it refuses in print. Clean-trained LoRA is not robust (GSM8K 25 to 35 under 10% noise of any type). Trained on the three test noise types it reaches 47 to 51 on GSM8K: 5 to 13 points below the decoder under flips and writing noise, level under OCR noise, and level or ahead on Grade 1 CommonsenseQA. On XSTest (string match) the fine-tuned models refuse 10.5 to 11.5% of unsafe prompts in clean Grade 2 braille against 37.5 to 42.0% in print, and 4 to 7% under noise; the decoder stays within 7.5 points of print. The decoder is the costlier at inference (1 to 3.5 s per question against about 0.02 s for answering). Details: NOTES.md (2026-12-11).

- "Changing the model does not buy robustness": **not supported** for noise-trained fine-tuning; **supported** for clean-trained input layers and LoRA.

## Photos: boundary diagnosis (2026-12-11)

Repairing word boundaries cannot close the photo gap to the 235B corrector: with oracle boundaries the decoder reads 41.5% of Grade 1 label words against 47.9%. The corrector also reads words outside the decoder's candidate lists (a perfect pick among them gives 45.5%). Details: NOTES.md (2026-12-11), `docs/reports/photo_boundaries.md`.

## Photos: decoder plus corrector (2026-12-11)

On real photos the decoder and a large LLM corrector are complementary. Qwen3-235B correcting our decoder's reading reaches 52.0 to 54.3% of label words in Grade 1 and 49.3 to 52.1% in Grade 2, against 48.0 and 40.9% when it corrects liblouis's reading (gains +4.0 to +6.3 and +8.4 to +11.2 points, all 95% intervals exclude zero) and 21 to 23% for liblouis alone. Details: NOTES.md (2026-12-11).

## Decoder against noise-trained plain LoRA: paired bootstrap intervals (2026-12-12)

Command: `python scripts/bootstrap_lora_vs_decoder.py` (10,000 resamples, seed 0, items paired; liblouis 3.32.0; data as in the two runs compared). Output `exp/ci/lora_vs_decoder.json`. CPU only.
Decoder = revision 3 joint decoding, stock Qwen3-1.7B answers. LoRA = noise-trained plain LoRA (seed 0) reading Braille ASCII. Difference is decoder minus LoRA, in points, with 95% interval.

| Grade | Input | CSQA dec / LoRA | CSQA diff | GSM8K dec / LoRA | GSM8K diff |
|---|---|---|---|---|---|
| 1 | clean | 68.0 / 75.4 | -7.5 [-10.1, -4.8] | 79.2 / 85.8 | -6.5 [-8.8, -4.2] |
| 1 | 10% flips | 63.6 / 64.1 | -0.5 [-3.8, 2.8] | 59.5 / 50.5 | +9.0 [6.3, 11.8] |
| 1 | 10% writing | 62.2 / 63.7 | -1.6 [-4.7, 1.5] | 56.2 / 51.0 | +5.2 [2.5, 7.7] |
| 1 | 10% OCR | 56.4 / 64.8 | -8.4 [-11.5, -5.2] | 49.1 / 50.1 | -1.0 [-3.7, 1.7] |
| 2 | clean | 68.1 / 70.8 | -2.7 [-5.5, 0.1] | 79.8 / 84.0 | -4.2 [-6.6, -1.9] |
| 2 | 10% flips | 62.7 / 58.2 | +4.5 [1.1, 7.9] | 59.7 / 47.0 | +12.7 [9.9, 15.5] |
| 2 | 10% writing | 62.8 / 58.5 | +4.3 [1.1, 7.5] | 55.0 / 47.7 | +7.4 [4.6, 10.2] |
| 2 | 10% OCR | 57.3 / 59.3 | -2.0 [-5.3, 1.2] | 50.3 / 48.8 | +1.5 [-1.1, 4.2] |

Of 12 noisy cells the decoder is significantly ahead in 6 (all four GSM8K flips and writing cells, Grade 2 CSQA flips and writing), the LoRA in 1 (Grade 1 CSQA OCR), and 5 are ties. The LoRA is significantly ahead on clean braille in 3 of 4 cells. One LoRA training seed; the intervals cover test items only.

## Chinese: plain LoRA fine-tuning baseline on the same data (2026-12-12)

Full report: `docs/reports/chinese_lora.md` (commit cb77be9; code 06173ba). Commands: `python scripts/zh_lora.py train|eval ...` (LoRA on the stock tokenizer, Braille ASCII, 12,000 steps, seed 0), `python scripts/zh_eval.py --llm Qwen3-8B` (our reader with the 8B prior, weights tuned on dev). liblouis 3.32.0; Vision-Braille corpora as in `docs/reports/chinese.md`. 6.8 GPU-hours.

Test CER (%) with 95% interval; difference is LoRA minus ours, paired (positive = our reader better). 100% rows use the 1,832 test sentences in the Full-Tone release.

| Size | Tones kept | Ours | LoRA | Difference |
|---|---|---|---|---|
| 1.7B | 10% | 2.87 [2.47, 3.33] | 4.36 [4.00, 4.76] | +1.49 [1.09, 1.83] |
| 1.7B | 0% | 2.94 [2.55, 3.40] | 4.38 [4.02, 4.78] | +1.44 [1.04, 1.78] |
| 1.7B | 100% | 1.51 [1.33, 1.71] | 3.78 [3.53, 4.05] | +2.27 [2.01, 2.54] |
| 8B | 10% | 2.80 [2.41, 3.26] | 2.93 [2.70, 3.18] | +0.13 [-0.27, 0.46], p = 0.48 |
| 8B | 0% | 2.87 [2.48, 3.33] | 2.95 [2.72, 3.20] | +0.08 [-0.31, 0.42], p = 0.63 |
| 8B | 100% | 1.44 [1.26, 1.64] | 2.50 [2.28, 2.77] | +1.06 [0.81, 1.34] |

BLEU at 10% tones: ours 94.77 vs LoRA 92.08 (1.7B); 94.88 vs 94.44 (8B). Dev CER (same 1,000 sentences): 1.7B ours 3.57 vs LoRA 4.90; 8B ours 3.52 vs LoRA 2.97.
Cost: LoRA training 1.3 (1.7B) and 2.7 (8B) GPU-hours; our reader and braille prior 1.3. Inference 0.014 and 0.019 s per sentence (LoRA) against about 0.40 s (ours, includes model load, so an upper bound). One seed per system.

## Chinese: wider candidate beam (2026-12-12)

Full section in `docs/reports/chinese_lora.md` (commit 3ae582c; `scripts/zh_rescore.py` d1befdd). Beam 32 and 64 run once each, scored with the Qwen3-1.7B and Qwen3-8B priors, weights tuned on dev per beam and prior; dev selects beam 64 for both priors. 4.1 GPU-hours. The 100%-tone set was not rerun.

| Beam | Correct sentence in beam, dev (10% / 0%) | test (10% / 0%) | Best-candidate CER, test | Inference per sentence |
|---|---|---|---|---|
| 16 | 76.9 / 75.5 | 73.6 / 72.7 | 2.12 / 2.19 | 0.40 s |
| 32 | 80.2 / 79.1 | 77.1 / 76.3 | 1.80 / 1.80 | 0.78 s |
| 64 | 83.0 / 82.2 | 80.2 / 79.7 | 1.51 / 1.52 | 1.55 s |

Test CER (%) with 95% interval; dev CER at 10% / 0% tones.

| Prior | Beam | Dev CER | Test, 10% tones | Test, 0% tones |
|---|---|---|---|---|
| 1.7B | 16 | 3.57 / 3.66 | 2.87 [2.47, 3.33] | 2.94 [2.55, 3.40] |
| 1.7B | 32 | 2.79 / 2.89 | 2.62 [2.26, 3.07] | 2.69 [2.33, 3.14] |
| 1.7B | 64 | 2.69 / 2.77 | 2.50 [2.14, 2.94] | 2.56 [2.20, 3.00] |
| 8B | 16 | 3.52 / 3.60 | 2.80 [2.41, 3.26] | 2.87 [2.48, 3.33] |
| 8B | 32 | 2.73 / 2.79 | 2.54 [2.17, 2.98] | 2.60 [2.24, 3.05] |
| 8B | 64 | 2.61 / 2.64 | 2.38 [2.02, 2.82] | 2.48 [2.12, 2.92] |

Paired differences at beam 64 (positive = our reader better): size-matched LoRA minus ours, 1.7B +1.86 [1.47, 2.18] (10%) and +1.82 [1.43, 2.14] (0%); 8B +0.55 [0.17, 0.86], p = 0.006 (10%) and +0.47 [0.09, 0.79], p = 0.02 (0%). Beam 16 minus beam 64: +0.37 to +0.42, all intervals exclude zero. At beam 32 the 8B pair is +0.39 [0.01, 0.71] (10%) and +0.35 [-0.03, 0.66] (0%).

## English decoder: wider candidate list (2026-12-12)

Full report: `docs/reports/english_beam.md` (commit 578b51d; `scripts/english_beam_ci.py`; `nc_realimg.py --out` c50202f). Revision 3 joint decoding with k = 16, 32, 64 candidates per word, Qwen3-1.7B prior, weights retuned on dev per k; dev selects k=64 in every cell. liblouis 3.32.0. 6.4 GPU-hours (dev 3.6, CSQA decode 2.5, photos 0.2). Only CSQA under OCR noise was rerun on test (full test at k=64 would cost about 34 GPU-hours).

Dev words, 10% noise: correct word among candidates / word accuracy after joint decoding (%).

| Grade | k | Flips | Writing | OCR |
|---|---|---|---|---|
| 1 | 16 | 98.4 / 97.6 | 97.4 / 96.3 | 93.0 / 90.7 |
| 1 | 32 | 99.0 / 98.1 | 98.3 / 96.9 | 94.5 / 92.0 |
| 1 | 64 | 99.2 / 98.4 | 98.8 / 97.5 | 95.8 / 92.7 |
| 2 | 16 | 98.0 / 97.1 | 96.8 / 95.4 | 93.3 / 91.1 |
| 2 | 32 | 98.6 / 97.8 | 97.6 / 96.2 | 94.8 / 92.5 |
| 2 | 64 | 98.9 / 98.0 | 98.1 / 96.5 | 95.8 / 93.0 |

Decoding time doubles with each doubling of k (Grade 1 dev run: 1,074 s, 2,231 s, 4,439 s).

Test CSQA, 10% OCR noise, Qwen3-1.7B prior and answerer, 1,221 questions, paired 95% intervals.

| Grade | k=16 | k=64 | k=64 minus k=16 | Noise-trained LoRA | k=64 minus LoRA |
|---|---|---|---|---|---|
| 1 | 56.4 | 60.5 | +4.1 [2.2, 6.0] | 64.8 | -4.3 [-7.4, -1.2] |
| 2 | 57.2 | 60.4 | +3.1 [1.4, 4.9] | 59.3 | +1.1 [-2.1, 4.3] |

Photos, word accuracy, 1.7B prior.

| Grade | k=16 | k=32 | k=64 | k=32 minus k=16 | k=64 minus k=16 |
|---|---|---|---|---|---|
| 1 (351 images) | 37.1 | 39.2 | 37.7 | +2.1 [0.7, 3.5] | +0.6 [-1.2, 2.3] |
| 2 (44 images) | 35.0 | 35.1 | 36.3 | +0.2 [-0.8, 1.2] | +1.3 [-0.4, 3.2] |

Dev chose 64, so the photo result is k=64: no significant gain. Photos stay far below the 235B corrector (48.0, 40.9).

## English decoder, wider candidate list: GSM8K under OCR noise (2026-12-12)

Section appended to `docs/reports/english_beam.md` (commit 9c11b45; `scripts/english_beam_ci.py`). Test GSM8K, 10% OCR noise, k=64 with the dev-tuned weights, Qwen3-1.7B prior and answerer, 1,319 questions, same prompts and extraction as the k=16 runs. 10.5 GPU-hours (decodes 5.27 and 5.15, answering 0.05); the English wider-list study totals 16.9.

| Grade | k=16 | k=64 | k=64 minus k=16 | Noise-trained LoRA | k=64 minus LoRA |
|---|---|---|---|---|---|
| 1 | 49.1 [46.5, 51.9] | 51.6 [49.0, 54.3] | +2.5 [0.7, 4.2] | 50.1 [47.4, 52.8] | +1.5 [-1.1, 4.2] |
| 2 | 50.3 [47.6, 53.0] | 53.9 [51.2, 56.6] | +3.6 [2.0, 5.2] | 48.8 [46.1, 51.5] | +5.1 [2.5, 7.7] |

Decoding at k=64 took about 5.2 hours per grade on one H200 against about 1.3 at k=16 (about 14 s per question, including the two extra readings the script writes).

## Noise-trained plain LoRA: three training seeds against the decoder (2026-12-12)

Commands: `bash scripts/phasec_noise_seeds_submit.sh` (seeds 1 and 2, same recipe as seed 0), `python scripts/lora_seeds_vs_decoder.py --seeds 0,1,2` (output `exp/ci/lora_seeds_vs_decoder.json`). liblouis 3.32.0. About 4.7 GPU-hours (training 1.8, evaluation 2.8).
Decoder = revision 3 joint decoding at k=16, stock Qwen3-1.7B answers. Difference = decoder minus the seed-averaged LoRA, paired 95% bootstrap interval over test items; sd = sample std of LoRA accuracy over the three seeds.

| Grade | Input | Task | Decoder | LoRA seeds 0 / 1 / 2 | LoRA mean (sd) | Difference |
|---|---|---|---|---|---|---|
| 1 | clean | CSQA | 68.0 | 75.4 / 74.9 / 74.5 | 74.9 (0.5) | -6.9 [-9.3, -4.6] |
| 1 | clean | GSM8K | 79.2 | 85.8 / 86.9 / 85.4 | 86.0 (0.8) | -6.8 [-8.8, -4.8] |
| 1 | flips | CSQA | 63.6 | 64.1 / 63.5 / 63.1 | 63.5 (0.5) | +0.0 [-2.9, 2.9] |
| 1 | flips | GSM8K | 59.5 | 50.5 / 52.1 / 50.6 | 51.1 (0.9) | +8.5 [6.0, 11.0] |
| 1 | writing | CSQA | 62.2 | 63.7 / 63.4 / 66.5 | 64.5 (1.7) | -2.4 [-5.1, 0.4] |
| 1 | writing | GSM8K | 56.2 | 51.0 / 50.2 / 52.2 | 51.2 (1.0) | +5.0 [2.6, 7.4] |
| 1 | OCR | CSQA | 56.4 | 64.8 / 65.5 / 64.5 | 65.0 (0.5) | -8.5 [-11.4, -5.7] |
| 1 | OCR | GSM8K | 49.1 | 50.1 / 51.6 / 50.8 | 50.8 (0.7) | -1.7 [-4.1, 0.8] |
| 2 | clean | CSQA | 68.1 | 70.8 / 68.1 / 69.4 | 69.4 (1.3) | -1.4 [-3.8, 1.2] |
| 2 | clean | GSM8K | 79.8 | 84.0 / 83.6 / 84.4 | 84.0 (0.4) | -4.2 [-6.3, -2.1] |
| 2 | flips | CSQA | 62.7 | 58.2 / 58.2 / 56.8 | 57.8 (0.8) | +5.0 [2.0, 7.9] |
| 2 | flips | GSM8K | 59.7 | 47.0 / 48.1 / 46.8 | 47.3 (0.7) | +12.5 [10.0, 15.0] |
| 2 | writing | CSQA | 62.8 | 58.5 / 56.8 / 58.2 | 57.8 (0.9) | +5.0 [2.1, 7.8] |
| 2 | writing | GSM8K | 55.0 | 47.7 / 47.5 / 46.8 | 47.3 (0.5) | +7.7 [5.3, 10.2] |
| 2 | OCR | CSQA | 57.3 | 59.3 / 59.5 / 59.7 | 59.5 (0.2) | -2.2 [-5.1, 0.7] |
| 2 | OCR | GSM8K | 50.3 | 48.8 / 48.3 / 48.5 | 48.5 (0.3) | +1.8 [-0.5, 4.2] |

LoRA print accuracy per seed: GSM8K G1 88.7 / 88.9 / 89.5, G2 89.4 / 81.9 / 88.2; CSQA G1 74.8 / 74.7 / 75.6, G2 76.3 / 74.7 / 76.6.
The pattern of the one-seed table holds: of 12 noisy cells the decoder is significantly ahead in 6, the LoRA in 1, 5 are ties.

## Decoder at k=64 against the seed-averaged noise-trained LoRA, OCR noise (2026-12-12)

Command: `python scripts/k64_vs_lora_seeds.py` (output `exp/ci/k64_vs_lora_seeds.json`; paired bootstrap over test items, 10,000 resamples, seed 0; LoRA per-item score averaged over seeds 0 to 2). CPU only.

| Grade | Task | Decoder k=64 | LoRA mean | Difference |
|---|---|---|---|---|
| 1 | GSM8K | 51.6 | 50.8 | +0.8 [-1.6, 3.2] |
| 1 | CSQA | 60.5 | 65.0 | -4.4 [-7.2, -1.7] |
| 2 | GSM8K | 53.9 | 48.5 | +5.4 [3.1, 7.7] |
| 2 | CSQA | 60.4 | 59.5 | +0.9 [-1.9, 3.7] |

Same reading as against seed 0 alone. The paper now quotes these.

## Chinese same-data LoRA, three seeds (Qwen3-1.7B; 8B pending)

Seeds 1 and 2 use the seed-0 recipe (Braille ASCII, 12,000 steps) with only `--seed` changed. Test CER, 2,000 sentences, paired bootstrap (10,000 resamples, seed 0). Command: `bash scripts/zh_seed_ci_submit.sh` (job 624689); outputs `exp/zh/lora/ci_seeds_k{16,64}_1.7b.json`.

| Tones | LoRA seeds 0 / 1 / 2 | LoRA mean (sd) | Ours, beam 16 | LoRA mean minus ours | Ours, beam 64 | LoRA mean minus ours |
|---|---|---|---|---|---|---|
| 10% | 4.36 / 4.39 / 4.31 | 4.35 (0.04) | 2.87 | +1.48 [1.10, 1.80] | 2.50 | +1.85 [1.48, 2.15] |
| 0% | 4.38 / 4.45 / 4.40 | 4.41 (0.04) | 2.94 | +1.47 [1.08, 1.79] | 2.56 | +1.85 [1.47, 2.15] |

The seed spread (0.04 CER) is far below the gap, so the 1.7B lead does not depend on the seed. Exact sentence match: ours 62.3 (beam 16) and 64.9 (beam 64) against 46.9 for the LoRA mean. Training cost 2.7 GPU-hours for the two 1.7B seeds. The 8B seeds are training (jobs 624453, 624459); their intervals are queued as job 624690.

## Chinese same-data LoRA, three seeds (Qwen3-8B; completes the section above)

Jobs 624453, 624459 (training), 624690 (intervals); outputs `exp/zh/lora/ci_seeds_k{16,64}_8b.json`. Our reader uses the same 8B model as print prior.

| Tones | LoRA seeds 0 / 1 / 2 | LoRA mean (sd) | Ours, beam 16 | LoRA mean minus ours | Ours, beam 64 | LoRA mean minus ours |
|---|---|---|---|---|---|---|
| 10% | 2.93 / 2.88 / 2.90 | 2.90 (0.03) | 2.80 | +0.10 [-0.32, 0.45] | 2.38 | +0.52 [0.12, 0.85], p=0.014 |
| 0% | 2.95 / 2.90 / 2.91 | 2.92 (0.03) | 2.87 | +0.05 [-0.37, 0.40] | 2.48 | +0.44 [0.04, 0.77], p=0.037 |

The seed-0 reading holds: a tie at beam 16 and a significant lead at beam 64 against the seed average. Against seeds 1 and 2 alone at 0% tones the beam-64 interval just touches zero ([-0.01, 0.79]); the seed average is the comparison we report. Exact match: ours 66.9 (beam 64) against 57.8. All four seed runs took 8.3 GPU-hours (2 x 1.4 for 1.7B, 2 x 2.7 for 8B, plus evaluations). The 100%-tone comparison still uses LoRA seed 0 only.

## Chinese: three seeds of our reader (2026-12-13)

The reader and the braille cell LM were retrained with seeds 1 and 2 (same recipe), the 64-candidate beam rerun on dev and test, and the four decoder weights re-tuned on dev per seed and prior. Helper report: `docs/reports/chinese_lora.md`, section "Seeds of our reader" (commits `dc9698d`, `1405622`); runs in `exp/zh/seeds/s{1,2}/`, intervals in `exp/zh/seeds/ci_k64_{1.7b,8b}.json`. 8.1 GPU-hours.

Test CER (%) at beam 64, per reader seed:

| Prior | Tones | Seed 0 | Seed 1 | Seed 2 | Mean (sd) |
|---|---|---|---|---|---|
| 1.7B | 10% | 2.50 | 2.69 | 2.53 | 2.57 (0.10) |
| 1.7B | 0% | 2.56 | 2.71 | 2.59 | 2.62 (0.08) |
| 8B | 10% | 2.38 | 2.70 | 2.49 | 2.52 (0.16) |
| 8B | 0% | 2.48 | 2.60 | 2.56 | 2.55 (0.06) |

Seed-averaged reader against seed-averaged LoRA (paired bootstrap, 10,000 resamples, seed 0; positive means ours is better):

| Prior | Tones | Ours | LoRA | LoRA minus ours | Seed-0 reader only |
|---|---|---|---|---|---|
| 1.7B | 10% | 2.57 | 4.35 | +1.78 [1.40, 2.09] | +1.85 [1.48, 2.15] |
| 1.7B | 0% | 2.62 | 4.41 | +1.79 [1.40, 2.10] | +1.85 [1.47, 2.15] |
| 8B | 10% | 2.52 | 2.90 | +0.38 [-0.04, 0.73], p=0.07 | +0.52 [0.12, 0.85] |
| 8B | 0% | 2.55 | 2.92 | +0.38 [-0.03, 0.72], p=0.07 | +0.44 [0.04, 0.77] |

**The 8B lead at beam 64 is not significant once the reader is seed-averaged.** Seed 0 was the best reader seed at 8B. Every reader seed is still below every 8B LoRA seed (worst 2.70, best LoRA 2.88); exact match 66.8 against 57.8 (8B), 64.8 against 46.9 (1.7B). The beam does not vary across seeds (correct sentence in beam 79.8 to 80.2%); the differences come from ranking. Beam 16 was not rerun, so the beam-16 numbers rest on reader seed 0. This supersedes the claim of a significant 8B lead in the sections above.

## English decoder: three seeds of our reader, GSM8K (2026-12-13)

The character reader, translator, word prior and braille cell LM were retrained with seeds 1 and 2 for both grades, and the decoder settings re-tuned on dev per seed. GSM8K test, 10% noise, k=16, same noisy items and answering command as seed 0. Helper report: `docs/reports/english_reader_seeds.md` (commits `897a808`, `fe0015f`, `b632ef7`); runs in `exp/nc/seeds/s{1,2}/g{1,2}/`, intervals in `exp/nc/seeds/ci_gsm8k.json`. 20.5 GPU-hours. CommonsenseQA and the clean condition were cut for budget and still rest on reader seed 0.

| Grade | Noise | Seed 0 | Seed 1 | Seed 2 | Mean (sd) | Pipeline | Noise-trained LoRA (3 seeds) | Decoder minus LoRA | Seed-0 reader only |
|---|---|---|---|---|---|---|---|---|---|
| 1 | flips | 59.51 | 59.97 | 57.77 | 59.08 (1.16) | 21.23 | 51.05 | +8.0 [5.7, 10.4] | +8.5 [6.0, 11.0] |
| 1 | writing | 56.18 | 56.48 | 55.50 | 56.05 (0.50) | 23.50 | 51.15 | +4.9 [2.7, 7.2] | +5.0 [2.6, 7.4] |
| 1 | OCR | 49.13 | 49.73 | 48.45 | 49.10 (0.64) | 26.61 | 50.82 | -1.7 [-3.9, 0.5] | -1.7 [-4.1, 0.8] |
| 2 | flips | 59.74 | 60.12 | 58.76 | 59.54 (0.70) | 22.90 | 47.29 | +12.3 [10.0, 14.6] | +12.5 [10.0, 15.0] |
| 2 | writing | 55.04 | 56.18 | 56.03 | 55.75 (0.62) | 23.50 | 47.34 | +8.4 [6.2, 10.7] | +7.7 [5.3, 10.2] |
| 2 | OCR | 50.34 | 50.11 | 50.34 | 50.26 (0.13) | 28.96 | 48.52 | +1.7 [-0.3, 3.8] | +1.8 [-0.5, 4.2] |

Every GSM8K claim holds: no interval changes sign or significance. The reader's seed sd (0.1 to 1.2) is in line with the LoRA's (0.3 to 1.0), unlike Chinese.

**Open issue found by the helper and confirmed:** the decoder's answers (`exp/nc/g*/qa_qwen`, also k=64) were generated with `max_tokens` 1024, while the LoRA evaluations and the Phase A pipeline rows used 8192 and the paper caption says 8,192. Temperature is 0.0 in all. 16 of 1,319 answers are truncated in G1 OCR, so the mismatch works against the decoder by at most about a point. Re-answering every decoder output at 8192 is running; the numbers above will be superseded by that.

## Token limit: decoder answers redone at 8,192 (2026-12-13)

Audit and re-answering by the helper (`docs/reports/english_reader_seeds.md`, section "Token limit"; commits `969dc2a`, `fea973e`; cells in `exp/nc/seeds/token_limit.json`). All runs are greedy (temperature 0.0). Qwen decoder, k=64, reader-seed and Qwen correction-baseline answers were at 1024 and are now redone at 8192 in `*_8k` directories; pipeline, word reader, LoRA and 235B rows were already at 8192. Llama rows are all at 1024 (like for like among themselves); their re-answering is running. 3.8 GPU-hours.

No claim changes; the largest shift is 0.4 points. CommonsenseQA cells are identical at both limits.

GSM8K, 10% noise, k=16, three reader seeds at 8192, minus three-seed noise-trained LoRA (supersedes the table in the previous section):

| Grade | Noise | Decoder mean (sd) | Difference |
|---|---|---|---|
| 1 | flips | 59.11 (1.19) | +8.1 [5.7, 10.4] |
| 1 | writing | 56.13 (0.42) | +5.0 [2.8, 7.2] |
| 1 | OCR | 49.15 (0.91) | -1.7 [-3.9, 0.6] |
| 2 | flips | 59.94 (0.61) | +12.7 [10.4, 14.9] |
| 2 | writing | 55.70 (0.36) | +8.4 [6.1, 10.7] |
| 2 | OCR | 50.07 (0.19) | +1.5 [-0.5, 3.6] |

Seed-0 decoder at 8192 (GSM8K): G1 clean 79.2, flips 59.5, writing 56.3, OCR 49.4; G2 clean 80.0, flips 59.9, writing 55.4, OCR 50.0. k=64 under OCR at 8192 minus LoRA: GSM8K G1 51.6, +0.7 [-1.7, 3.2]; G2 53.8, +5.2 [3.0, 7.5]; CSQA unchanged (-4.4 [-7.2, -1.7], +0.9 [-1.9, 3.7]). Decoder lead over spell check and LLM correction unchanged (21.6 to 39.7 points GSM8K, 9.2 to 27.9 CSQA).

## Main noise table at 8,192 tokens for every row (2026-12-13)

The Llama decoder, pipeline, print, correction and cross-decoder rows were re-answered at 8192 (helper; report section "Token limit", commits `f0c32fb`, `998f898`; all cells with the previously printed values in `exp/nc/seeds/table_nc_8k.json`). 3.1 GPU-hours (6.9 for both re-answering rounds). No cell moves by more than 0.5 points and no verdict changes.

Recovery of the pipeline's loss at 10% noise, 8192: CommonsenseQA 58% to 91% (Qwen 58 to 85, Llama 62 to 91), GSM8K 39% to 67% (Qwen 39 to 62, Llama 46 to 67); low end Qwen Grade 2 OCR, high end Llama Grade 1 flips. Clean GSM8K cost 0.8 to 4.4 points. Smallest lower bound over the word reader +1.1; over the pipeline +11.8. Spell check and the second correction prompt win back at most 17.5% and 35.1% of the CommonsenseQA loss and at most 2% of the GSM8K loss; the first correction prompt with Llama wins back 3% to 9% on GSM8K. Decoder lead over spell check and the second prompt 8.2 to 39.7 points.

## English decoder: three reader seeds on CommonsenseQA and clean braille (2026-12-13)

Reader seeds 1 and 2 (already trained), k=16, Qwen3-1.7B, all answers at 8192 tokens. Helper report: `docs/reports/english_reader_seeds.md`, section "CommonsenseQA" (commits `2aab227`, `7e524f2`, `f34bbf2`); all cells in `exp/nc/seeds/ci_all_8k.json`. 7.0 GPU-hours.

CommonsenseQA, 10% noise:

| Gr. | Noise | Seeds 0 / 1 / 2 | Mean (sd) | Pipeline | Recovered | Decoder minus 3-seed LoRA | Seed-0 reader only |
|---|---|---|---|---|---|---|---|
| 1 | flips | 63.55 / 63.47 / 63.47 | 63.50 (0.05) | 36.04 | 85% | -0.0 [-2.8, 2.8] | +0.0 [-2.9, 2.9] |
| 1 | writing | 62.16 / 63.64 / 63.55 | 63.12 (0.83) | 38.74 | 82% | -1.4 [-4.0, 1.1] | -2.4 [-5.1, 0.4] |
| 1 | OCR | 56.43 / 57.58 / 56.76 | 56.92 (0.59) | 40.21 | 60% | -8.0 [-10.7, -5.4] | -8.5 [-11.4, -5.7] |
| 2 | flips | 62.74 / 63.14 / 63.88 | 63.25 (0.58) | 36.77 | 84% | +5.5 [2.7, 8.2] | +5.0 [2.0, 7.9] |
| 2 | writing | 62.82 / 62.82 / 61.75 | 62.46 (0.62) | 37.35 | 81% | +4.6 [1.9, 7.4] | +5.0 [2.1, 7.8] |
| 2 | OCR | 57.25 / 56.35 / 58.07 | 57.22 (0.86) | 42.26 | 57% | -2.3 [-5.0, 0.4] | -2.2 [-5.1, 0.7] |

Clean braille:

| Data | Gr. | Seeds 0 / 1 / 2 | Mean (sd) | Pipeline | Minus pipeline | Seed 0 only | Minus noise-trained LoRA (3 seeds) | Minus clean-trained LoRA (seed 0) |
|---|---|---|---|---|---|---|---|---|
| GSM8K | 1 | 79.23 / 77.94 / 76.72 | 77.96 (1.26) | 81.50 | -3.5 [-4.5, -2.5] | -2.3 [-3.3, -1.3] | -8.1 [-10.0, -6.1] | -9.4 [-11.6, -7.2] |
| GSM8K | 2 | 79.98 / 80.44 / 79.53 | 79.98 (0.46) | 80.74 | -0.8 [-1.7, 0.2] | -0.8 [-1.9, 0.3] | -4.0 [-6.0, -2.0] | -7.3 [-9.4, -5.2] |
| CSQA | 1 | 67.98 / 67.73 / 67.90 | 67.87 (0.13) | 68.06 | -0.2 [-0.7, 0.3] | -0.1 [-0.6, 0.4] | -7.0 [-9.4, -4.7] | -5.9 [-8.3, -3.5] |
| CSQA | 2 | 68.06 / 68.14 / 67.90 | 68.03 (0.12) | 68.06 | -0.0 [-0.6, 0.5] | +0.0 [-0.6, 0.6] | -1.4 [-3.9, 1.1] | -2.3 [-5.2, 0.6] |

Every verdict against the fine-tune matches reader seed 0. One number gets worse: the clean Grade 1 GSM8K cost against the pipeline is 3.5 points on the seed average, not 2.3 (seed 0 was the best of three there). Qwen recovery on seed means: CommonsenseQA 57% to 85%, GSM8K 39% to 61%. Still on one reader seed: Llama rows, k=64, photos.

## Chinese, 100% tones: LoRA seeds 1 and 2 (2026-12-13)

`bash scripts/zh_fulltone_seeds_submit.sh` (jobs 626480 to 626485; outputs `exp/zh/lora/ci_seeds_fulltone_{1.7b,8b}.json`). 1,832 test sentences, our reader at beam 16 (reader seed 0). The re-run reproduces the earlier 10per and notone CERs of each seed exactly. About 0.15 GPU-hours.

| Size | LoRA seeds 0 / 1 / 2 | LoRA mean (sd) | Ours | LoRA mean minus ours |
|---|---|---|---|---|
| 1.7B | 3.78 / 3.79 / 3.74 | 3.77 (0.03) | 1.51 | +2.26 [2.03, 2.49] |
| 8B | 2.50 / 2.33 / 2.31 | 2.38 (0.11) | 1.44 | +0.94 [0.70, 1.20] |

The full-tone lead holds at both sizes against the seed average. Our reader here still has one seed.

## Decoder components and a clean/noisy gate (2026-12-14)

The LLM print prior carries most of the correction; the braille prior alone recovers about half; with the LLM present the braille prior adds nothing measurable on test question answering. A question-level gate with no LLM removes the decoder's cost on clean braille. Full report with every interval: `docs/reports/decoder_ablation.md` (helper commit `5ed2a84`). Qwen3-1.7B answering, 8,192 tokens, reader seed 0, 10% noise, paired bootstrap (10k, seed 0). GPU: 13.6 h.

Variants: (a) reader top-1; (b) + channel; (c) + braille prior, no LLM in the reader; (d) + LLM prior, no braille prior; (e) full.

| Data | Gr. | Input | Pipeline | (a) | (b) | (c) | (d) | (e) | LoRA, 3 seeds |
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

- (d) minus (e): -0.7 to +0.6 in all 16 cells, none significant.
- (c) share of the full decoder's gain over the bare reader: 51% to 80% on GSM8K, 38% to 54% on CommonsenseQA. (c) is 7 to 35 points above the pipeline in every noisy cell and decodes 3 to 4.5 times faster than (e) (GSM8K 0.65 to 0.83 s against 1.49 to 2.83 s per question).
- (c) against the three-seed noise-trained LoRA: ahead on GSM8K under flips (+5.5 [3.0, 8.0], +7.5 [5.1, 10.0]) and Grade 2 writing (+4.4 [2.0, 6.9]); level on Grade 1 writing; behind under OCR noise and in every noisy CommonsenseQA cell (-3.1 to -15.2).
- (b) is 0 to 4.9 points below (a) under noise: the channel without a prior does not help.
- The clean GSM8K cost comes from the priors: the bare reader matches liblouis on clean input.

**Gate (liblouis if a question is judged clean, full decoder otherwise).** Detector: share of words where the reader's top reading disagrees with liblouis (Grade 1; balanced accuracy 97.2 dev and test), or a logistic combination of that, the liblouis round trip and the cell-LM score (Grade 2; 91.1 / 91.2). Fit on 10,000 dev questions per grade. False alarms on clean input: 1.7% (G1), 9.7% (G2). Noisy questions judged clean: 10% noise 0.0 to 0.9%; 5% 0.8 to 7.2%; 2% 6.2 to 28.2%.

| Gr. | Data | Clean: pipeline / decoder / gated | Gated minus decoder, clean | Gated minus decoder, 10% noise |
|---|---|---|---|---|
| 1 | GSM8K | 81.5 / 79.2 / 81.4 | +2.2 [1.2, 3.3] | 0.0 in all three |
| 1 | CSQA | 68.1 / 68.0 / 68.1 | +0.1 n.s. | 0.0, 0.0, -0.1 n.s. |
| 2 | GSM8K | 80.7 / 80.0 / 80.9 | +0.9 [0.0, 1.9] n.s. | 0.0, 0.0, -0.2 n.s. |
| 2 | CSQA | 68.1 / 68.1 / 68.1 | 0.0 n.s. | -0.1 n.s., 0.0, -0.5 [-0.9, -0.2] (OCR) |

Not measured: gated accuracy at 2% and 5% noise (no decoder answers exist there); reader seeds 1 and 2; Llama.

Runs: `exp/nc/g{1,2}/inputs_abl`, `exp/nc/g{1,2}/qa_abl_8k`, `exp/nc/g{1,2}/qgate`, `exp/nc/ablation/{ci,qgate}.json`. Code: `brltok/nc_ablation.py`, `brltok/nc_qgate.py`, `scripts/nc_ablation_*.py`, `scripts/nc_qgate*.py`, tests in `tests/test_nc_ablation.py`, `tests/test_nc_qgate.py`.

## Noise-rate curve: 0, 2, 5, 10% (2026-12-14)

Qwen3-1.7B answers at 8,192 tokens, reader seed 0, gate exactly as fit before, LoRA = 3 seeds of noise-trained plain LoRA, paired bootstrap (10k, seed 0). Full 40-row table, all intervals and the dev-only threshold table are in `docs/reports/decoder_ablation.md`, section "Noise-rate curve" (commit 23e4f72). Runs: `exp/nc/g{1,2}/inputs_curve`, `exp/nc/g{1,2}/qa_curve_8k`, `exp/nc/curve/pipe_8k`, `exp/phaseC/g{1,2}_plainnz_lora_s{0,1,2}/eval_curve`, `exp/nc/ablation/curve.json`. Scripts: `scripts/nc_curve_{inputs,ci}.py`, `scripts/nc_curve_submit.sh`. liblouis 3.32.0. 18.2 GPU-hours (decoding 13.9, LoRA answering 3.9, pipeline 0.2, decoder answering 0.2).

| Data | Gr. | Noise | Rate | Pipeline | Decoder | Gated | LoRA | Noisy sent to rules |
|---|---|---|---|---|---|---|---|---|
| GSM8K | 1 | flips | 2% | 61.4 | 75.5 | 75.1 | 78.5 | 4.5% |
| GSM8K | 1 | flips | 5% | 41.6 | 69.1 | 69.2 | 68.2 | 0.4% |
| GSM8K | 1 | writing | 2% | 63.1 | 74.5 | 74.3 | 78.6 | 6.2% |
| GSM8K | 1 | writing | 5% | 45.3 | 68.4 | 68.4 | 69.1 | 0.5% |
| GSM8K | 1 | OCR | 2% | 64.5 | 72.4 | 72.6 | 78.0 | 13.2% |
| GSM8K | 1 | OCR | 5% | 42.4 | 60.0 | 60.1 | 64.4 | 1.5% |
| GSM8K | 2 | flips | 2% | 63.7 | 75.9 | 75.7 | 76.9 | 19.2% |
| GSM8K | 2 | flips | 5% | 40.1 | 68.4 | 68.2 | 64.1 | 2.9% |
| GSM8K | 2 | writing | 2% | 63.3 | 75.7 | 74.6 | 75.3 | 20.7% |
| GSM8K | 2 | writing | 5% | 44.9 | 68.3 | 67.5 | 64.0 | 3.5% |
| GSM8K | 2 | OCR | 2% | 63.7 | 71.0 | 69.1 | 75.0 | 33.5% |
| GSM8K | 2 | OCR | 5% | 47.0 | 64.1 | 63.5 | 62.3 | 7.3% |
| CSQA | 1 | flips | 2% | 59.5 | 67.6 | 66.7 | 73.2 | 8.2% |
| CSQA | 1 | flips | 5% | 47.7 | 65.5 | 65.6 | 70.5 | 1.2% |
| CSQA | 1 | writing | 2% | 60.3 | 66.5 | 66.6 | 74.0 | 11.1% |
| CSQA | 1 | writing | 5% | 49.0 | 65.7 | 65.5 | 70.7 | 1.6% |
| CSQA | 1 | OCR | 2% | 62.1 | 66.8 | 66.5 | 73.7 | 21.4% |
| CSQA | 1 | OCR | 5% | 54.5 | 63.1 | 62.7 | 71.0 | 6.1% |
| CSQA | 2 | flips | 2% | 59.1 | 67.6 | 66.5 | 68.2 | 12.5% |
| CSQA | 2 | flips | 5% | 46.7 | 65.8 | 65.6 | 63.8 | 3.0% |
| CSQA | 2 | writing | 2% | 61.3 | 68.1 | 67.3 | 67.0 | 15.5% |
| CSQA | 2 | writing | 5% | 49.6 | 65.6 | 65.4 | 65.6 | 4.4% |
| CSQA | 2 | OCR | 2% | 61.2 | 67.1 | 65.6 | 68.2 | 22.0% |
| CSQA | 2 | OCR | 5% | 52.8 | 64.9 | 64.7 | 66.2 | 7.0% |

- Decoder minus pipeline: +4.8 to +14.1 at 2%, +8.7 to +28.3 at 5%; every interval excludes zero. The pipeline loses 17 to 20 GSM8K points at 2% noise.
- Gated minus decoder at 2%: Grade 1 at most -0.9, significant in 1 of 6 cells (clean GSM8K gain +2.2). Grade 2 -0.7 to -1.9, significant in 5 of 6 (clean GSM8K gain +0.9 [0.0, 1.9]). At 5%: significant in 1 of 12 (Grade 2 GSM8K writing -0.8 [-1.4, -0.4]).
- Gated minus LoRA: at 2% LoRA ahead in 7 of 12 (all six Grade 1 cells and Grade 2 GSM8K OCR; 3.4 to 7.4 points), 5 ties. At 5% LoRA ahead in 4 (Grade 1 GSM8K OCR and all Grade 1 CSQA; 4.3 to 8.4), 6 ties, ours ahead in 2 (Grade 2 GSM8K flips +4.1 [1.8, 6.4], writing +3.4 [1.2, 5.7]).
- Dev only (detection, no answers): no threshold removes the 2% misses. Grade 1: 8.9% missed as fit; 6.8% at 10% clean false alarms. Grade 2: 20.0% as fit; 14.1% at 14.5% clean false alarms.
- The pipeline at 2% and 5% flips was re-answered for this curve. The Phase A answers used the same code and prompts and were also valid (their 47.4 on clean CSQA was exact-match scoring; choice-scored it is 68.06), so the curve and the Phase A noise table are two runs and differ by up to 0.5 points.

## Reading versus answering: LoRA answers from our decoder's print (2026-12-14)

Noise-trained plain LoRA of the matching grade, 3 seeds averaged per item, 8,192 tokens, reader seed 0, gate as fit, paired bootstrap (10k, seed 0). Full 40-cell table with intervals and gated columns: `docs/reports/decoder_ablation.md`, section "Reading versus answering" (commit 491b095). Runs: `exp/phaseC/g{1,2}_plainnz_lora_s{0,1,2}/{eval_dec,eval_dec_curve,eval_gated_rules}`, `exp/nc/ablation/read_vs_answer.json`. Scripts: `scripts/nc_rva_{inputs,ci}.py`, `scripts/nc_rva_job.sh`. liblouis 3.32.0. 7.6 GPU-hours.

Answering gain of the LoRA on print (LoRA mean minus stock): GSM8K G1 89.0 vs 83.0 (+6.0 [4.2, 7.9]), G2 86.5 vs 83.0 (+3.5 [1.5, 5.4]; seed 1 is an outlier at 81.9 against 89.4 and 88.2); CSQA G1 75.0 vs 68.3 (+6.7 [4.5, 9.1]), G2 75.8 vs 68.3 (+7.5 [5.2, 9.8]).

Decoder then LoRA against LoRA reading the braille itself (ahead / level / behind):

| Rate | Cells | Decoder then LoRA | Gated then LoRA |
|---|---|---|---|
| 0% | 4 | 1 / 3 / 0 | 2 / 2 / 0 |
| 2% | 12 | 7 / 5 / 0 | 7 / 5 / 0 |
| 5% | 12 | 12 / 0 / 0 | 12 / 0 / 0 |
| 10% | 12 | 12 / 0 / 0 | 12 / 0 / 0 |

- Reading gain at 5% and 10%: +1.7 to +16.5, all intervals exclude zero. The five level cells at 2% are the two GSM8K OCR cells and the three Grade 1 CSQA cells.
- Decoder then LoRA beats decoder then stock by 2.9 to 11.7 points in all 40 cells; it is the best system measured at every rate.
- Grade 2 LoRA reading clean CSQA braille scores 69.4, 6.4 below its print score; through the decoder 75.7.
- On clean GSM8K both readers lose about 3 points against LoRA-on-print (decoder 2.7 and 3.4, LoRA 3.0 and 2.5).
- Gate with LoRA answering: +2.3 [1.4, 3.3] on clean G1 GSM8K, +1.6 [0.8, 2.5] on G2; still about -1.0 on G2 GSM8K at 2% writing and OCR.

## Three reader seeds, interim: clean and 10% noise (2026-12-14)

Full tables: `docs/reports/decoder_ablation.md`, section "Three reader seeds" (commit a37dc94). Reader averaged per item over training seeds 0, 1, 2; LoRA over its three seeds; paired bootstrap, 10,000 resamples, seed 0. Rows at 2% and 5% still have reader seed 0 only.

- Reader then LoRA minus LoRA reading braille, 10% noise: ahead in 12 of 12 conditions on the seed average and on each reader seed, by 3.6 to 16.2 points.
- Clean braille: 1 ahead / 2 level / 1 behind (was 1 / 3 / 0 on seed 0). Grade 1 GSM8K is behind by 1.2 [-2.5, -0.0]; seed 0 was the best of the three there (+0.4, -1.2, -2.9). Grade 2 CommonsenseQA ahead by 6.1 [4.6, 7.7].
- Over all 40 conditions: 32 ahead, 7 level, 1 behind. Over the 36 damaged conditions: 31 ahead, 5 level, 0 behind.
- Reader then LoRA minus reader then stock: +2.9 to +11.6 in all 40 conditions, every interval above zero.
- Standard deviation over reader seeds: at most 1.62 points (clean Grade 1 GSM8K); at 10% noise at most 1.19.

## Three reader seeds, final: all 40 conditions (2026-12-14)

Supersedes the interim entry above. Full tables: `docs/reports/decoder_ablation.md`, section "Three reader seeds" (commit d8184cc); intervals in `exp/nc/ablation/seeds3.json`; scripts `scripts/nc_seeds3_job.sh`, `scripts/nc_seeds3_ci.py`. Reader averaged per item over training seeds 0, 1, 2; LoRA over its three seeds; paired bootstrap, 10,000 resamples, seed 0. GPU time 41.1 hours (decoding 27.4, LoRA answering 13.4, stock answering 0.4).

- Reader then LoRA against LoRA reading braille (ahead / level / behind): 0% 1 / 2 / 1; 2% 7 / 5 / 0; 5% 12 / 0 / 0; 10% 12 / 0 / 0. Lead 1.8 to 10.5 points at 5%, 3.6 to 16.2 at 10%, up to 8.4 at 2%. The one cell behind is clean Grade 1 GSM8K, -1.2 [-2.5, -0.0].
- Reader then LoRA minus reader then stock: +2.7 to +11.6 in all 40 conditions, every interval above zero.
- Reader then stock minus pipeline, no gate: 2% +4.5 to +12.7; 5% +8.9 to +28.8; 10% +15.0 to +37.9.
- Reader then stock against LoRA reading braille (ahead / level / behind): 2% 0 / 5 / 7 (LoRA ahead by 3.6 to 7.4); 5% 2 / 6 / 4; 10% 6 / 5 / 1.
- Standard deviation over reader seeds: at most 1.65 points (Grade 1 GSM8K, 2% writing).
- Not run on seeds 1 and 2: the component ablation and the gate. Those numbers remain reader seed 0.

## What the reader fixes: reading quality on GSM8K questions (2026-12-14)

Each system's text compared with the written question, 1,319 GSM8K questions, dot flips, reader seed 0, Qwen3-1.7B answers at 8,192 tokens. Command: `/usr/bin/python3 scripts/nc_read_analysis.py` (CPU only); output `exp/nc/ablation/read_analysis.json`. Words are aligned with difflib; a number is any word containing a digit.

| Grade | Rate | Words right, BT / reader | All numbers right, BT / reader | Question exact, BT / reader | Reader: accuracy if exact | Reader: accuracy if a number is wrong |
|---|---|---|---|---|---|---|
| 1 | 2% | 91.6 / 99.4 | 80.0 / 92.4 | 3.1 / 80.1 | 81.7 | 7.0 |
| 1 | 5% | 80.5 / 99.0 | 60.1 / 84.5 | 0.1 / 63.5 | 82.3 | 5.9 |
| 1 | 10% | 64.2 / 97.8 | 36.5 / 74.1 | 0.1 / 39.3 | 83.8 | 6.2 |
| 2 | 2% | 93.4 / 99.4 | 81.5 / 92.3 | 7.4 / 78.5 | 82.9 | 6.9 |
| 2 | 5% | 84.4 / 98.7 | 56.6 / 83.7 | 0.5 / 58.8 | 83.9 | 7.9 |
| 2 | 10% | 71.2 / 97.3 | 35.3 / 74.2 | 0.0 / 33.9 | 85.7 | 5.9 |

- A question the reader reads exactly is answered as well as print (81.7 to 85.7 against 83.0), so the reader's remaining gap to print is reading error.
- When any number is read wrong, accuracy is 6 to 8% for the reader and 7 to 23% for back-translation.
- The reader's remaining errors are concentrated in numbers: at 10% it reads 97 to 98% of words and 91% of numbers.
- Writing and OCR profiles at 2%: same pattern (reader 98.6 to 99.4% of words; exact 54.8 to 75.4%). The 5% and 10% writing and OCR rows were not computed because the matching back-translation answer files are in other directories.
- Chinese, seed 0, 1.7B, 2,000 test sentences: reader and LoRA both exactly right on 838, reader only 407, LoRA only 101, neither 654.
- Qualitative examples used in the paper: GSM8K Grade 2, 10% flips, items 84, 134 (reader exact, back-translation wrong) and 1117 (reader misreads 459 as 450).

## Any prior, any answerer (2026-12-15)

CommonsenseQA / GSM8K accuracy at 10% damage, Grade 2, mean of flips / writing / OCR, computed from existing answer files (`exp/nc/g2/qa_qwen_8k`, `qa_llama_8k`, `qa_llamadec_qwen_8k`, `qa_qwendec_llama_8k`; Qwen3-235B rows from `docs/reports/frontier.md`). No new runs.

| Answering LLM | Back-translation | Reader, Qwen3-1.7B prior | Reader, Llama 3.1 8B prior |
|---|---|---|---|
| Qwen3-1.7B | 38.8 / 25.1 | 60.9 / 55.1 | 60.6 / 57.0 |
| Llama 3.1 8B | 41.1 / 28.5 | 64.7 / 58.0 | 64.3 / 60.2 |
| Qwen3-235B | 61.1 / 46.3 | 81.9 / 68.6 | 81.9 / 69.7 |

Changing the prior moves the mean by at most 2.2 points; every pairing is 20.8 to 31.9 points above back-translation. Grade 1 means: Qwen answering 60.7 / 55.1 (own prior) and 62.2 / 57.1 (Llama prior); Llama answering 65.8 / 58.8 (Qwen prior) and 66.4 / 61.0 (own prior); 235B answering 82.1 / 69.3 and 83.1 / 70.9.

## Chinese ablation at 64 candidates, three reader runs (2026-12-15)

Test CER with 10% of tones kept, Qwen3-1.7B prior, from `exp/zh/beam/k64/eval_Qwen3-1.7B.json` and `exp/zh/seeds/s{1,2}/k64/eval_Qwen3-1.7B.json` (runs 0 / 1 / 2, mean): proposer alone 4.64 / 5.18 / 4.68, 4.83; + tone channel 4.29 / 4.43 / 4.33, 4.35; + print prior 8.89 / 9.79 / 9.75, 9.48; + tone channel + print prior 2.51 / 2.69 / 2.54, 2.58; full reader 2.50 / 2.69 / 2.53, 2.57; + braille prior alone 9.15 / 10.03 / 10.13. The paper table now uses these means; it previously showed the 16-candidate single run (4.4, 4.3, 4.5, 2.9).

## Chinese braille with cell damage (2026-12-23)

The damage-trained reader (64 candidates, channel and priors tuned once on a mixed dev set) is ahead of the damage-trained Qwen3-1.7B LoRA in all ten conditions; the paired interval excludes zero in nine (not 10per with 10% OCR damage). Details, paths and commands: `docs/reports/chinese_damage.md`; numbers from `exp/zh/damage/{table,ci}.json` and `exp/zh/damage/ours/eval.json`.

Test CER (%). 10per columns: 2,000 sentences. fulltone columns: the 1,832 that align.

| System | 10per clean | w5 | w10 | o5 | o10 | fulltone clean | w5 | w10 | o5 | o10 |
|---|---|---|---|---|---|---|---|---|---|---|
| **Damage-trained reader + channel + priors (64 candidates)** | **3.16** | **6.99** | **11.55** | **8.35** | **14.87** | **1.21** | **2.17** | **3.88** | **2.76** | **5.80** |
| Damage-trained reader alone (top candidate) | 9.20 | 15.81 | 23.44 | 19.76 | 29.57 | 2.66 | 5.33 | 10.55 | 7.65 | 14.82 |
| Same, old tone channel in place of the damage channel | 3.17 | 6.99 | 11.56 | 8.36 | 14.89 | 1.22 | 2.17 | 3.88 | 2.78 | 5.84 |
| Best candidate in the beam (ceiling) | 2.05 | 5.59 | 10.09 | 6.99 | 13.08 | 0.42 | 1.23 | 2.73 | 1.74 | 4.51 |
| Damage-trained LoRA, Qwen3-1.7B | 6.72 | 10.55 | 15.88 | 11.03 | 15.46 | 3.38 | 5.90 | 9.36 | 6.59 | 10.00 |
| Clean-trained LoRA, Qwen3-1.7B | 4.36 | 23.15 | 47.06 | 21.53 | 44.05 | 3.78 | 25.85 | 51.76 | 20.63 | 43.68 |
| Clean-trained reader pipeline (16 candidates) | 2.87 | 25.80 | 51.30 | 23.74 | 45.29 | 1.54 | 27.48 | 54.17 | 22.83 | 47.50 |
| Vision-Braille mT5 (released) | 25.58 | 38.87 | 51.92 | 38.75 | 48.12 | 20.58 | 34.54 | 47.33 | 32.36 | 44.27 |

Damage-trained LoRA minus damage-trained reader, CER points, paired bootstrap over sentences (10,000 resamples, seed 0), 95% interval and p:

| Condition | Difference | Interval | p |
|---|---|---|---|
| 10per clean | 3.56 | 2.56 to 4.63 | < 0.0002 |
| 10per w5 | 3.56 | 2.17 to 4.95 | < 0.0002 |
| 10per w10 | 4.33 | 2.42 to 6.33 | < 0.0002 |
| 10per o5 | 2.68 | 1.19 to 4.17 | 0.0006 |
| 10per o10 | 0.59 | -1.03 to 2.12 | 0.46 |
| fulltone clean | 2.17 | 1.97 to 2.39 | < 0.0002 |
| fulltone w5 | 3.73 | 3.28 to 4.14 | < 0.0002 |
| fulltone w10 | 5.48 | 4.73 to 6.18 | < 0.0002 |
| fulltone o5 | 3.82 | 3.06 to 4.74 | < 0.0002 |
| fulltone o10 | 4.20 | 3.26 to 5.07 | < 0.0002 |

### Chinese damage: Qwen3-8B as print prior (2026-12-24)

Same damage-trained reader and stored 64 candidates, rescored with Qwen3-8B (rev b968826d), weights tuned on the mixed dev set. `python scripts/zh_damage_eval.py tune --dir exp/zh/damage/reader/k64/features --name ours_8b --llm Qwen3-8B --tests ...`; jobs 686908 (rescoring, 16 min on one H200) and 686909.

| Prior | 10per clean | w5 | w10 | o5 | o10 | fulltone clean | w5 | w10 | o5 | o10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3-1.7B | 3.16 | 6.99 | 11.55 | 8.35 | 14.87 | 1.21 | 2.17 | 3.88 | 2.76 | 5.80 |
| Qwen3-8B | 3.04 | 6.81 | 11.38 | 8.25 | 14.57 | 1.08 | 2.03 | 3.66 | 2.63 | 5.64 |

### Chinese damage: all 20 conditions, 1.7B and 8B (2026-12-24)

Conditions: clean; dot flips 2/5/10% (f); writing 2/5/10% (w); OCR 2/5/10% (o); on 10%-tone (2,000 sentences) and full-tone braille (1,832). Jobs 688482-688506 (`scripts/zh_damage_complete_submit.sh`, `scripts/zh_damage_extra_submit.sh`), about 18 GPU-hours. Intervals: `exp/zh/damage/ci_all.json` (1.7B), `ci_8b_all.json` (8B), paired bootstrap, 10,000 resamples.

Test CER (%), columns clean, f2, f5, f10, w2, w5, w10, o2, o5, o10:

| System | 10%-tone | full tone |
|---|---|---|
| Reader, 1.7B prior (`ours`) | 3.16, 3.89, 6.32, 9.93, 4.40, 6.99, 11.55, 5.23, 8.35, 14.87 | 1.21, 1.47, 2.12, 3.27, 1.46, 2.17, 3.88, 1.69, 2.76, 5.80 |
| Reader, 8B prior (`ours_8b`) | 3.04, 3.79, 6.12, 9.74, 4.25, 6.81, 11.38, 5.08, 8.25, 14.57 | 1.08, 1.34, 1.93, 3.10, 1.34, 2.03, 3.66, 1.54, 2.63, 5.64 |
| Damage-trained LoRA 1.7B | 6.72, 7.93, 9.95, 16.39, 8.89, 10.55, 15.88, 8.27, 11.03, 15.46 | 3.38, 4.49, 6.13, 10.40, 4.48, 5.90, 9.36, 4.48, 6.59, 10.00 |
| Damage-trained LoRA 8B (`lora_q8b`) | 4.59, 4.93, 6.77, 9.78, 5.52, 6.47, 9.81, 5.32, 7.40, 11.83 | 1.94, 2.50, 3.56, 6.27, 2.52, 3.44, 5.59, 2.63, 3.68, 6.54 |
| Best candidate in the reader's beam | 2.05, 2.69, 4.90, 8.32, 3.09, 5.59, 10.09, 3.90, 6.99, 13.08 | 0.42, 0.63, 1.17, 2.15, 0.62, 1.23, 2.73, 0.81, 1.74, 4.51 |

Clean-trained reader with 64 candidates (`reader_clean_k64`; clean, w5, w10, o5, o10): 10%-tone 2.50, 21.10, 45.07, 19.84, 39.75; full tone 1.46, 22.24, 47.57, 18.63, 41.76.

- **1.7B:** the reader is ahead of the fine-tuned LLM in all 20 conditions and the interval excludes zero in 19 (10%-tone o10: 0.59, -1.03 to 2.12).
- **8B, full tone:** the reader is ahead in all 10, interval excludes zero in 9 (o10: 0.90, -0.06 to 1.81).
- **8B, 10% of tones:** the reader is ahead on clean (1.55, 0.44 to 3.11), f2 and w2; level on f5, f10, o2, w5, o5; **behind on w10 (-1.57, -3.05 to -0.17) and o10 (-2.74, -4.69 to -0.66)**.
- **Exact sentences:** the reader reads more sentences exactly than the fine-tuned LLM in all 20 conditions at both sizes, including where its CER is higher (8B, 10%-tone w10: 37.3 against 23.4%; o10: 27.2 against 20.0%).
- **The beam is the limit on tone-less heavy damage:** the fine-tuned 8B (9.81, 11.83) is below the best candidate in the reader's beam (10.09, 13.08) on 10%-tone w10 and o10.
