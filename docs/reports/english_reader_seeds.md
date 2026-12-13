# English noisy-channel reader: training-seed variation (2026-12-13)

**Result: every GSM8K claim holds when our reader is averaged over three training seeds.** The reader's seed spread is 0.1 to 1.2 points, no interval changes sign, and no claim gains or loses significance.

## What was run

For seeds 1 and 2 and both grades, with the seed-0 recipe and only `--seed` changed:

- **Reseeded (retrained):** the character reader, the translator used by the chain likelihood, the word prior, and the braille cell LM (`scripts/nc_train.py`, `scripts/nc_train_cell_lm.py`). The held-out word list is the same as for seed 0 (`--heldout-from`).
- **Re-tuned on dev per seed:** the likelihood form, channel rate and weights, with the same grid and the same dev sentences and dev noise as seed 0 (`scripts/nc_dev.py`).
- **Not reseeded:** the error channel (no trained parameters), the print prior and answering model (stock Qwen3-1.7B, revision 70d244cc), the test noise (same noisy items as seed 0, `data/v2inputs`).
- **Test:** GSM8K test (1,319 items), 10% flips, writing and OCR noise, k=16, joint decoding with the Qwen3-1.7B prior, answered by Qwen3-1.7B with the seed-0 command (`scripts/phaseA_eval.py`, thinking off, greedy, same prompts and extraction).

**Cut to fit the 20 GPU-hour budget, in the order given:** the clean condition and CommonsenseQA. The CommonsenseQA claims (G2 flips and writing +5.0, G1 OCR -8.5) and the clean-braille cost therefore still rest on reader seed 0.

Dev selection per seed (setting "both"; word accuracy on the dev report half, joint decoding, flips / writing / OCR):

| Grade | Seed | Selected likelihood | Reader weight | Dev word accuracy |
|---|---|---|---|---|
| 1 | 0 | chain, mix 0.1, + reader 1.0 | 1.0 | 97.6 / 96.3 / 90.7 |
| 1 | 1 | chain, mix 0.1 | 2.0 | 97.7 / 96.3 / 90.8 |
| 1 | 2 | chain, mix 0.05, + reader 0.5 | 1.0 | 97.6 / 96.4 / 90.9 |
| 2 | 0 | chain, mix 0.2, + reader 0.25 | 2.0 | 97.1 / 95.4 / 91.1 |
| 2 | 1 | chain, mix 0.2, + reader 0.25 | 2.0 | 97.3 / 95.3 / 91.6 |
| 2 | 2 | chain, mix 0.2, + reader 0.25 | 2.0 | 97.2 / 95.5 / 91.4 |

The correct word is among the 16 candidates for the same share of dev words in every seed (within 0.4 points).

## GSM8K accuracy per reader seed (%, 10% noise)

| Grade | Noise | Seed 0 | Seed 1 | Seed 2 | Mean (sd) | Pipeline | Recovered, mean (per seed) |
|---|---|---|---|---|---|---|---|
| 1 | flips | 59.51 | 59.97 | 57.77 | 59.08 (1.16) | 21.23 | 61% (62, 63, 59) |
| 1 | writing | 56.18 | 56.48 | 55.50 | 56.05 (0.50) | 23.50 | 55% (55, 55, 54) |
| 1 | OCR | 49.13 | 49.73 | 48.45 | 49.10 (0.64) | 26.61 | 40% (40, 41, 39) |
| 2 | flips | 59.74 | 60.12 | 58.76 | 59.54 (0.70) | 22.90 | 61% (61, 62, 60) |
| 2 | writing | 55.04 | 56.18 | 56.03 | 55.75 (0.62) | 23.50 | 54% (53, 55, 55) |
| 2 | OCR | 50.34 | 50.11 | 50.34 | 50.26 (0.13) | 28.96 | 39% (40, 39, 40) |

Recovered is (decoder - pipeline) / (print - pipeline) with print 83.0. The seed-averaged decoder is 21.3 to 37.9 points above the pipeline in every cell, with intervals from [18.7, 23.9] to [35.1, 40.6].

## Seed-averaged decoder against the seed-averaged noise-trained LoRA

Paired bootstrap over test items, 10,000 resamples, seed 0. Each system's per-item score is its mean over three seeds. Positive means the decoder is better.

| Grade | Noise | Decoder, 3 seeds | LoRA, 3 seeds | Difference | With reader seed 0 only |
|---|---|---|---|---|---|
| 1 | flips | 59.08 | 51.05 | +8.0 [5.7, 10.4] | +8.5 [6.0, 11.0] |
| 1 | writing | 56.05 | 51.15 | +4.9 [2.7, 7.2] | +5.0 [2.6, 7.4] |
| 1 | OCR | 49.10 | 50.82 | -1.7 [-3.9, 0.5], p = 0.13 | -1.7 [-4.1, 0.8] |
| 2 | flips | 59.54 | 47.29 | +12.3 [10.0, 14.6] | +12.5 [10.0, 15.0] |
| 2 | writing | 55.75 | 47.34 | +8.4 [6.2, 10.7] | +7.7 [5.3, 10.2] |
| 2 | OCR | 50.26 | 48.52 | +1.7 [-0.3, 3.8], p = 0.09 | +1.8 [-0.5, 4.2] |

- Each single reader seed gives the same verdict in every cell: significant leads under flips and writing (smallest single-seed lead +4.3 [1.8, 6.8]), ties under OCR.
- The largest seed spread is G1 flips (sd 1.16; seed 2 is 1.7 to 2.2 below the others). The other cells have sd 0.1 to 0.7. The LoRA's spread on the same cells is 0.3 to 1.0.
- The paper's "5 to 13 points under two of three noise types" stays correct (4.9 to 12.3 with both systems seed-averaged).

## Not as planned

- GPU time was 20.5 hours against the 20-hour budget (training 5.3, dev selection 1.2, decoding 13.8, answering 0.1).
- Eleven of twelve decoding jobs and three of four dev jobs ended as FAILED in Slurm from the known vLLM teardown abort after their outputs were written; all 12 decode metadata files and all 12 answer files (1,319 lines each) are complete.
- Noted while reading seed-0 files, outside this task: `exp/nc/g{1,2}/qa_qwen/config.json` records `max_tokens: 1024` (16 of 1,319 GSM8K answers truncated in G1 OCR), while the paper's table caption says 8,192 tokens. The seed runs here use the same command as seed 0, so the comparison is like for like.

## Reproduce

```
bash scripts/nc_reader_seeds_submit.sh "1 2"        # jobs 626021 to 626048
python scripts/nc_reader_seeds_ci.py --seeds 0,1,2 --out exp/nc/seeds/ci_gsm8k.json
```

Runs: `exp/nc/seeds/s{1,2}/g{1,2}/` (`reader`, `translator`, `wordprior`, `cell_lm`, `dev`, `inputs_qwen`, `qa_qwen`); intervals in `exp/nc/seeds/ci_gsm8k.json`. Each result file holds its command, git commit and Slurm job; liblouis 3.32.0; code at commits 897a808 and fe0015f. Seed-0 outputs in `exp/nc/g{1,2}` are untouched.

## Token limit

**Result: the limit does not matter for the decoder's numbers. Re-answered at 8,192 tokens, no decoder cell moves by more than 0.4 points and no claim changes.** The mismatch was real: the decoder outputs, the reader seeds, the k=64 runs, the correction baselines and all Llama rows were answered at `max_tokens` 1024, while the Qwen pipeline rows, the LoRA evals, the word-reader rows and the 235B rows used 8192.

### Audit

Every run is greedy (temperature 0.0) with the chat template and seed 0; thinking is off except where marked. "Truncated" is the count stored in `result.json`, summed over the run's cells. From `python scripts/audit_tokens.py exp/nc exp/v2llm exp/phaseA exp/baselines exp/frontier exp/phaseC exp/vocab/v2`.

| Result | Directory | Answerer | Limit | Truncated |
|---|---|---|---|---|
| Decoder k=16, seed 0 | `exp/nc/g{1,2}/qa_qwen` | Qwen3-1.7B | **1024** | 160, 167 of 30,480 |
| Decoder k=16, Llama decodes and answers | `exp/nc/g{1,2}/qa_llama` | Llama 3.1 8B | **1024** | 330, 370 of 30,480 |
| Decoder, Llama decodes, Qwen answers | `exp/nc/g{1,2}/qa_llamadec_qwen` | Qwen3-1.7B | **1024** | 122, 163 of 30,480 |
| Decoder, Qwen decodes, Llama answers | `exp/nc/g{1,2}/qa_qwendec_llama` | Llama 3.1 8B | **1024** | 359, 380 of 30,480 |
| Decoder k=64, CommonsenseQA OCR | `exp/nc/g{1,2}/qa_qwen_k64` | Qwen3-1.7B | **1024** | 0 of 1,221 |
| Decoder k=64, GSM8K OCR | `exp/nc/g{1,2}/qa_qwen_k64_gsm` | Qwen3-1.7B | **1024** | 10, 13 of 1,319 |
| Reader seeds 1 and 2 (this report) | `exp/nc/seeds/s{1,2}/g{1,2}/qa_qwen` | Qwen3-1.7B | **1024** | 28 to 37 of 3,957 |
| Decoder, thinking on | `exp/nc/g{1,2}/qa_qwen_thinking` | Qwen3-1.7B, thinking | 32768 | 14 to 53 of 2,540 |
| Spell check | `exp/baselines/qa_spell_{qwen,llama}` | both | **1024** | 247, 529 of 20,320 |
| LLM correction | `exp/baselines/qa_llmfix_{qwen,llama}` | both | **1024** | 226, 489 of 20,320 |
| LLM correction, second prompt | `exp/baselines/qa_llmfix2_{qwen,llama}` | both | **1024** | 259, 341 of 20,320 |
| Pipeline and print, Qwen | `exp/v2llm/print_pipe` | Qwen3-1.7B | 8192 | 102 of 33,020 |
| Pipeline and print, Llama | `exp/v2llm/llama_print_pipe`, `llama_pipe_g2` | Llama 3.1 8B | **1024** | 304 of 12,700; 262 of 10,160 |
| Word reader (revision 2) | `exp/vocab/v2/g{1,2}_scratch_local_nonw_mix/llm_{rescore,hard,soft}` | Qwen3-1.7B | 8192 | 13 to 35 |
| Phase A, 8k runs | `exp/phaseA/qwen3-1.7b-8k`, `llama3.1-8b-instruct-8k` | both | 8192 | mostly braille-input cells |
| Noise-trained LoRA, three seeds | `exp/phaseC/g{1,2}_plainnz_lora_s{0,1,2}/eval` | merged LoRA | 8192 | 349 to 651 of 12,700 |
| Other Phase C evals | `exp/phaseC/*/eval*`, `base_print` | Qwen3-1.7B or merged | 8192 | |
| 235B answerer and corrector | `exp/frontier/{answer,answer_llmfix2,direct}` | Qwen3-235B | 8192 | 144, 130, 394 |

So the Qwen comparisons mixed limits (decoder and baselines at 1024 against pipeline and LoRA at 8192). The Llama rows are all at 1024, so they are like for like, but the table caption's "8,192 tokens" is wrong for them.

### Re-answered at 8192

`scripts/answer_8k.sh` re-answers the existing decoded inputs with the stored command plus `--max-tokens 8192 --max-model-len 10240` (the setting of the Qwen pipeline run). Nothing was re-decoded and no 1024 output was written. New directories:

- `exp/nc/g{1,2}/qa_qwen_8k` (all 24 cells per grade), `qa_qwen_k64_8k`, `qa_qwen_k64_gsm_8k`
- `exp/nc/seeds/s{1,2}/g{1,2}/qa_qwen_8k`
- `exp/baselines/qa_{spell,llmfix,llmfix2}_qwen_8k`
- Llama, partly: `exp/nc/g1/qa_llama_8k` and `exp/baselines/qa_spell_llama_8k` are complete.

**Not redone (still at 1024):** the Llama decoder in Grade 2, the Llama pipeline and print rows, the Llama LLM-correction rows, and both cross-decoder runs (`qa_llamadec_qwen`, `qa_qwendec_llama`). Llama at 8,192 tokens is slow because the truncated answers run to the limit; the two Llama jobs hit their 75-minute limit, and finishing them would exceed the 4 GPU-hour budget. The partial directories `exp/nc/g2/qa_llama_8k` and `exp/baselines/qa_llmfix_llama_8k` are incomplete and should not be used. On the eight Grade 1 Llama decoder cells that did finish, 8192 changes accuracy by 0.1 to 0.5 points (GSM8K 56.5 to 56.6 under OCR, 64.4 to 64.4 under flips, 62.4 to 61.9 under writing, 79.5 to 79.4 clean; CommonsenseQA within 0.3).

Truncated answers in the Qwen decoder runs fall from 160 and 167 to 26 and 41 of 30,480.

### Decoder k=16, reader seed 0: old (1024) against new (8192)

Pipeline and LoRA (three-seed mean) are at 8192 in both columns. Recovery uses print 83.0 (GSM8K) and 68.3 (CommonsenseQA). Differences are paired bootstrap, 10,000 resamples, seed 0.

| Data | Gr. | Noise | Pipeline | Decoder old | Decoder new | Recovered old / new | LoRA | Decoder minus LoRA, old | Decoder minus LoRA, new |
|---|---|---|---|---|---|---|---|---|---|
| GSM8K | 1 | clean | 81.5 | 79.2 | 79.2 | | 86.0 | -6.8 [-8.8, -4.8] | -6.8 [-8.8, -4.8] |
| GSM8K | 1 | flips | 21.2 | 59.5 | 59.5 | 62% / 62% | 51.1 | +8.5 [6.0, 11.0] | +8.5 [6.0, 10.9] |
| GSM8K | 1 | writing | 23.5 | 56.2 | 56.3 | 55% / 55% | 51.2 | +5.0 [2.6, 7.4] | +5.2 [2.8, 7.6] |
| GSM8K | 1 | OCR | 26.6 | 49.1 | 49.4 | 40% / 41% | 50.8 | -1.7 [-4.1, 0.8] n.s. | -1.4 [-3.9, 1.1] n.s. |
| GSM8K | 2 | clean | 80.7 | 79.8 | 80.0 | | 84.0 | -4.2 [-6.3, -2.1] | -4.0 [-6.1, -1.9] |
| GSM8K | 2 | flips | 22.9 | 59.7 | 59.9 | 61% / 62% | 47.3 | +12.5 [10.0, 15.0] | +12.6 [10.1, 15.1] |
| GSM8K | 2 | writing | 23.5 | 55.0 | 55.4 | 53% / 54% | 47.3 | +7.7 [5.3, 10.2] | +8.1 [5.7, 10.6] |
| GSM8K | 2 | OCR | 29.0 | 50.3 | 50.0 | 40% / 39% | 48.5 | +1.8 [-0.5, 4.2] n.s. | +1.5 [-0.8, 3.9] n.s. |
| CSQA | 1 | clean | 68.1 | 68.0 | 68.0 | | 74.9 | -6.9 [-9.3, -4.6] | same |
| CSQA | 1 | flips | 36.0 | 63.6 | 63.6 | 85% / 85% | 63.5 | +0.0 [-2.9, 2.9] n.s. | same |
| CSQA | 1 | writing | 38.7 | 62.2 | 62.2 | 79% / 79% | 64.5 | -2.4 [-5.1, 0.4] n.s. | same |
| CSQA | 1 | OCR | 40.2 | 56.4 | 56.4 | 58% / 58% | 65.0 | -8.5 [-11.4, -5.7] | same |
| CSQA | 2 | clean | 68.1 | 68.1 | 68.1 | | 69.4 | -1.4 [-3.8, 1.2] n.s. | same |
| CSQA | 2 | flips | 36.8 | 62.7 | 62.7 | 82% / 82% | 57.8 | +5.0 [2.0, 7.9] | same |
| CSQA | 2 | writing | 37.4 | 62.8 | 62.8 | 82% / 82% | 57.8 | +5.0 [2.1, 7.8] | same |
| CSQA | 2 | OCR | 42.3 | 57.3 | 57.3 | 58% / 58% | 59.5 | -2.2 [-5.1, 0.7] n.s. | same |

CommonsenseQA answers are short, so every CommonsenseQA cell is identical at both limits. With the 8192 answers the decoder is 15.0 to 38.3 points above the pipeline in every noisy cell, all intervals excluding zero; on clean GSM8K it is 2.3 below in Grade 1 ([-3.3, -1.3]) and 0.8 below in Grade 2 (not significant).

### GSM8K, three reader seeds, old against new

| Gr. | Noise | Seeds, old | Seeds, new | New mean (sd) | Avg decoder minus avg LoRA, old | New |
|---|---|---|---|---|---|---|
| 1 | flips | 59.51, 59.97, 57.77 | 59.51, 60.05, 57.77 | 59.11 (1.19) | +8.0 [5.7, 10.4] | +8.1 [5.7, 10.4] |
| 1 | writing | 56.18, 56.48, 55.50 | 56.33, 56.41, 55.65 | 56.13 (0.42) | +4.9 [2.7, 7.2] | +5.0 [2.8, 7.2] |
| 1 | OCR | 49.13, 49.73, 48.45 | 49.43, 49.89, 48.14 | 49.15 (0.91) | -1.7 [-3.9, 0.5] n.s. | -1.7 [-3.9, 0.6] n.s. |
| 2 | flips | 59.74, 60.12, 58.76 | 59.89, 60.58, 59.36 | 59.94 (0.61) | +12.3 [10.0, 14.6] | +12.7 [10.4, 14.9] |
| 2 | writing | 55.04, 56.18, 56.03 | 55.42, 56.10, 55.57 | 55.70 (0.36) | +8.4 [6.2, 10.7] | +8.4 [6.1, 10.7] |
| 2 | OCR | 50.34, 50.11, 50.34 | 50.04, 50.27, 49.89 | 50.07 (0.19) | +1.7 [-0.3, 3.8] n.s. | +1.5 [-0.5, 3.6] n.s. |

### k=64 under OCR noise, old against new

| Data | Gr. | k=64 old | k=64 new | Minus avg LoRA, old | New | k=64 minus k=16, old | New |
|---|---|---|---|---|---|---|---|
| GSM8K | 1 | 51.6 | 51.6 | +0.8 [-1.6, 3.2] n.s. | +0.7 [-1.7, 3.2] n.s. | +2.5 [0.7, 4.2] | +2.1 [0.3, 3.9] |
| GSM8K | 2 | 53.9 | 53.8 | +5.4 [3.1, 7.7] | +5.2 [3.0, 7.5] | +3.6 [2.0, 5.2] | +3.7 [2.0, 5.4] |
| CSQA | 1 | 60.5 | 60.5 | -4.4 [-7.2, -1.7] | same | +4.1 [2.2, 6.0] | same |
| CSQA | 2 | 60.4 | 60.4 | +0.9 [-1.9, 3.7] n.s. | same | +3.1 [1.4, 4.9] | same |

### Correction baselines answered by Qwen3-1.7B

At 8192 the spell-check and LLM-correction rows move by at most 0.4 points (for example GSM8K Grade 1 flips: spell 22.4 to 22.5, correction 24.0 to 23.9, second prompt 19.6 to 19.9). The decoder's lead over each baseline at 10% noise is unchanged: 21.6 to 39.7 points on GSM8K and 9.2 to 27.9 on CommonsenseQA with the 8192 answers, every interval excluding zero. All cells are in `exp/nc/seeds/token_limit.json`.

### Which claims change

None. Every sign and every significance verdict is the same at both limits. The largest shifts are 0.4 points in a decoder cell and 0.4 in a difference (GSM8K Grade 2 writing, +7.7 to +8.1). The paper can either cite the 8192 numbers for the Qwen decoder rows (they differ from the printed ones by 0.0 to 0.4) or keep the printed numbers and state the limit per row; the Llama rows need "1,024 tokens" in the caption unless they are re-answered.

GPU time: 3.8 hours (Qwen 1.3, Llama 2.5 before the time limit). Jobs 626262 to 626265; `scripts/answer_8k.sh`, `scripts/audit_tokens.py`, `scripts/token_limit_compare.py`.

### Second round: Llama rows and the full table at 8192

**Every row of Table tab:nc now exists at 8,192 tokens, and nothing in the table moves by more than 0.5 points.** The Llama rows of round one were finished by resuming the partial directories (`scripts/answer_8k.sh` groups `llama_c`, `llama_d`, `llama_e`, `qwen_c`; jobs 626303 to 626306). All `_8k` directories are now complete: every cell in each `result.json` has a full detail file and there are no stray partial files, so the warning above about `exp/nc/g2/qa_llama_8k` and `exp/baselines/qa_llmfix_llama_8k` no longer applies. `exp/nc/g2/qa_llama_8k` and the two cross-decoder directories hold only the joint-decoding conditions, which are the ones the paper reports.

Paper value -> 8192 value, CommonsenseQA / GSM8K. A star marks a cell whose printed digits differ. Paper values are from Table tab:nc of `acl_latex.tex` at Overleaf commit ac109b9. Machine-readable: `exp/nc/seeds/table_nc_8k.json` (`python scripts/table_nc_8k.py`). The Qwen pipeline and word-reader rows were already at 8192; the two stars there (37.4 -> 37.3 and, in the decoder column, 57.3 -> 57.2) are values ending in 5 that the paper rounded up.

**Qwen3 1.7B** (print 68.3 / 83.0, unchanged)

| Gr. | Input | Pipeline | Word reader | Noisy channel |
|---|---|---|---|---|
| 1 | clean | 68.1 / 81.5 -> 68.1 / 81.5 | 67.4 / 79.9 -> 67.4 / 79.9 | 68.0 / 79.2 -> 68.0 / 79.2 |
| 1 | 10% flips | 36.0 / 21.2 -> 36.0 / 21.2 | 57.7 / 56.0 -> 57.7 / 56.0 | 63.6 / 59.5 -> 63.6 / 59.5 |
| 1 | 10% writing | 38.7 / 23.5 -> 38.7 / 23.5 | 57.7 / 52.9 -> 57.7 / 52.9 | 62.2 / 56.2 -> 62.2 / 56.3 * |
| 1 | 10% OCR | 40.2 / 26.6 -> 40.2 / 26.6 | 52.4 / 42.5 -> 52.4 / 42.5 | 56.4 / 49.1 -> 56.4 / 49.4 * |
| 2 | clean | 68.1 / 80.7 -> 68.1 / 80.7 | 67.3 / 80.4 -> 67.3 / 80.4 | 68.1 / 79.8 -> 68.1 / 80.0 * |
| 2 | 10% flips | 36.8 / 22.9 -> 36.8 / 22.9 | 56.4 / 53.6 -> 56.4 / 53.6 | 62.7 / 59.7 -> 62.7 / 59.9 * |
| 2 | 10% writing | 37.4 / 23.5 -> 37.3 / 23.5 * | 56.0 / 50.6 -> 56.0 / 50.6 | 62.8 / 55.0 -> 62.8 / 55.4 * |
| 2 | 10% OCR | 42.3 / 29.0 -> 42.3 / 29.0 | 52.4 / 43.6 -> 52.4 / 43.6 | 57.3 / 50.3 -> 57.2 / 50.0 * |

**Llama 3.1 8B** (print 70.8 / 84.5, unchanged at 8192)

| Gr. | Input | Pipeline | Noisy channel |
|---|---|---|---|
| 1 | clean | 71.0 / 84.1 -> 70.9 / 83.8 * | 70.6 / 79.5 -> 70.7 / 79.4 * |
| 1 | 10% flips | 40.0 / 24.4 -> 40.0 / 24.2 * | 67.7 / 64.4 -> 68.0 / 64.4 * |
| 1 | 10% writing | 44.1 / 24.9 -> 44.1 / 24.9 | 67.1 / 62.4 -> 67.2 / 61.9 * |
| 1 | 10% OCR | 45.1 / 30.6 -> 45.0 / 30.5 * | 64.1 / 56.5 -> 64.0 / 56.6 * |
| 2 | clean | 70.9 / 83.8 -> 70.9 / 83.7 * | 70.9 / 81.2 -> 70.8 / 81.4 * |
| 2 | 10% flips | 37.4 / 26.2 -> 37.3 / 25.8 * | 65.9 / 64.7 -> 65.9 / 64.4 * |
| 2 | 10% writing | 41.9 / 28.4 -> 41.9 / 28.3 * | 66.4 / 60.1 -> 66.4 / 60.3 * |
| 2 | 10% OCR | 44.1 / 31.5 -> 44.1 / 31.4 * | 60.5 / 56.1 -> 60.6 / 55.9 * |

The Llama CommonsenseQA cells move by up to 0.3 although no CommonsenseQA answer was truncated at 1024; the 8192 runs use a longer context window setting (`--max-model-len 10240`), which changes batching, and greedy decoding in vLLM is not bit-identical across such settings.

**Correction baselines at 8192** (not in the table; the paper cites them in the text). CommonsenseQA / GSM8K:

| Model | Gr. | Input | Spell check | LLM correction | LLM correction, second prompt |
|---|---|---|---|---|---|
| Qwen | 1 | clean | 68.3 / 81.5 | 67.1 / 80.4 | 68.4 / 80.4 |
| Qwen | 1 | flips | 40.6 / 22.5 | 35.6 / 23.9 | 41.3 / 19.9 |
| Qwen | 1 | writing | 43.9 / 22.5 | 38.9 / 24.0 | 42.8 / 22.7 |
| Qwen | 1 | OCR | 42.8 / 25.7 | 42.1 / 27.4 | 47.3 / 27.8 |
| Qwen | 2 | clean | 68.3 / 80.7 | 67.1 / 80.2 | 68.4 / 80.5 |
| Qwen | 2 | flips | 37.5 / 20.2 | 35.3 / 21.3 | 43.5 / 21.2 |
| Qwen | 2 | writing | 40.8 / 22.9 | 36.7 / 24.3 | 43.2 / 24.2 |
| Qwen | 2 | OCR | 41.9 / 25.6 | 39.8 / 28.4 | 46.9 / 27.2 |
| Llama | 1 | clean | 70.8 / 83.4 | 20.4 / 79.6 | 64.9 / 81.4 |
| Llama | 1 | flips | 43.6 / 24.8 | 22.0 / 27.2 | 50.9 / 20.1 |
| Llama | 1 | writing | 47.1 / 25.2 | 25.7 / 30.5 | 53.0 / 22.4 |
| Llama | 1 | OCR | 47.1 / 29.4 | 23.8 / 34.4 | 53.6 / 28.7 |
| Llama | 2 | clean | 70.8 / 83.3 | 20.2 / 79.5 | 65.1 / 80.9 |
| Llama | 2 | flips | 40.6 / 25.4 | 18.9 / 27.7 | 47.7 / 21.9 |
| Llama | 2 | writing | 45.4 / 26.6 | 20.6 / 31.3 | 50.7 / 24.3 |
| Llama | 2 | OCR | 46.8 / 31.8 | 23.4 / 34.3 | 52.4 / 30.1 |

**Cross-decoder runs** move by at most 0.4 (CommonsenseQA / GSM8K, 1024 -> 8192): Llama decodes and Qwen answers, Grade 1 flips 63.7 / 62.0 -> 63.7 / 61.6, OCR 60.4 / 52.4 -> 60.4 / 52.2; Qwen decodes and Llama answers, Grade 1 flips 67.6 / 62.2 -> 67.7 / 62.4, Grade 2 clean 70.9 / 81.4 -> 70.9 / 81.8.

### Text claims recomputed at 8192

| Claim in the paper | At 8192 | Which cell gives each end |
|---|---|---|
| Recovers 58% to 90% on CommonsenseQA (abstract, introduction) | **58% to 91%** | low: Qwen, Grade 2, OCR (57.6%); high: Llama, Grade 1, flips (90.7%) |
| Recovers 39% to 67% on GSM8K | **39% to 67%** | low: Qwen, Grade 2, OCR (39.0%); high: Llama, Grade 1, flips (66.6%) |
| Qwen: 58% to 85% CommonsenseQA, 39% to 62% GSM8K | 58% to 85%, 39% to 62% | Grade 2 OCR to Grade 1 flips, both tasks |
| Llama: 61% to 90% CommonsenseQA, 46% to 67% GSM8K | **62% to 91%**, 46% to 67% | Grade 2 OCR (61.8%, 46.1%) to Grade 1 flips |
| Spell check and LLM correction win back at most 17% and 35% of the CommonsenseQA loss | 17.5% (Qwen, Grade 1, writing) and 35.1% (second prompt, Llama, Grade 1, flips) | so "17%" is on the edge of rounding to 18% |
| ...and none of the GSM8K loss | spell at most 2%, second prompt at most 2%; the first correction prompt with Llama wins back 3% to 9% | the same holds at 1024 (for example 30.6 against 24.9, Grade 1 writing), so "none" is true only for spell check and the second prompt |
| The decoder leads both by 8 to 40 points in every noisy cell | 8.2 to 39.7 against spell check and the second prompt; up to 47.0 against the first prompt | smallest: second prompt, Llama, Grade 2, OCR, CommonsenseQA (+8.2 [5.3, 11.1]) |
| Smallest lower bound over the pipeline across 24 noisy cells is +11.8 | +11.8 | Qwen, Grade 2, OCR, CommonsenseQA (+15.0 [11.8, 18.2]) |
| Smallest lower bound over the word reader across 12 cells is +1.0 | **+1.1** | Qwen, Grade 1, writing, GSM8K (+3.4 [1.1, 5.6]) |
| Clean GSM8K: 1.0 to 4.6 below the pipeline, significant in three of four | **0.8 to 4.4 below**, significant in three of four | Qwen G1 -2.3 [-3.3, -1.3]; Qwen G2 -0.8 [-1.9, 0.3] n.s.; Llama G1 -4.4 [-5.6, -3.2]; Llama G2 -2.3 [-3.3, -1.3] |
| Clean CommonsenseQA: every interval contains zero | holds | all four differences within 0.3 |

Only rounding-level edits follow for the paper: 90% -> 91% in the headline CommonsenseQA range, 61% to 90% -> 62% to 91% for Llama, 1.0 to 4.6 -> 0.8 to 4.4 on clean GSM8K, +1.0 -> +1.1 over the word reader, and the starred table cells. No sign or significance changes.

GPU time for the second round: 3.1 hours (Llama 3.0, Qwen 0.1); 6.9 hours for both rounds of re-answering.

## CommonsenseQA

**Result: the CommonsenseQA claims hold with three reader seeds. One clean-braille number gets worse: on clean Grade 1 GSM8K the seed-averaged decoder is 3.5 points below the pipeline, not 2.3.**

Reader seeds 1 and 2 (the readers and dev-selected settings from above, no retraining and no re-tuning) decoded CommonsenseQA dev (1,221 items) under 10% flips, writing and OCR noise, and the clean condition for both datasets, both grades, k=16, joint decoding, Qwen3-1.7B prior, same noisy items as seed 0. All answers in this section, including seed 0, the pipeline and the LoRA, are at `max_tokens` 8192. Paired bootstrap over items, 10,000 resamples, seed 0; a system's per-item score is its mean over seeds. Jobs 626414 to 626437 (`scripts/nc_reader_seeds_more_submit.sh`); intervals in `exp/nc/seeds/ci_all_8k.json` (`python scripts/nc_reader_seeds_ci2.py`).

### CommonsenseQA under 10% noise

| Gr. | Noise | Seeds 0 / 1 / 2 | Mean (sd) | Pipeline | Recovered, mean (per seed) | LoRA, 3 seeds | Avg decoder minus avg LoRA | Reader seed 0 only |
|---|---|---|---|---|---|---|---|---|
| 1 | flips | 63.55 / 63.47 / 63.47 | 63.50 (0.05) | 36.04 | 85% (85, 85, 85) | 63.53 | -0.0 [-2.8, 2.8] n.s. | +0.0 [-2.9, 2.9] n.s. |
| 1 | writing | 62.16 / 63.64 / 63.55 | 63.12 (0.83) | 38.74 | 82% (79, 84, 84) | 64.54 | -1.4 [-4.0, 1.1] n.s. | -2.4 [-5.1, 0.4] n.s. |
| 1 | OCR | 56.43 / 57.58 / 56.76 | 56.92 (0.59) | 40.21 | 60% (58, 62, 59) | 64.95 | -8.0 [-10.7, -5.4] | -8.5 [-11.4, -5.7] |
| 2 | flips | 62.74 / 63.14 / 63.88 | 63.25 (0.58) | 36.77 | 84% (82, 84, 86) | 57.77 | +5.5 [2.7, 8.2] | +5.0 [2.0, 7.9] |
| 2 | writing | 62.82 / 62.82 / 61.75 | 62.46 (0.62) | 37.35 | 81% (82, 82, 79) | 57.82 | +4.6 [1.9, 7.4] | +5.0 [2.1, 7.8] |
| 2 | OCR | 57.25 / 56.35 / 58.07 | 57.22 (0.86) | 42.26 | 57% (58, 54, 61) | 59.49 | -2.3 [-5.0, 0.4] n.s. | -2.2 [-5.1, 0.7] n.s. |

- **Against the fine-tune:** the same verdict in every cell as with reader seed 0. The decoder leads in Grade 2 under flips and writing, the fine-tune leads in Grade 1 under OCR noise, and the other three cells are ties.
- **Against the pipeline:** the seed-averaged decoder is 15.0 to 27.5 points ahead in every cell; the smallest lower bound is +11.9 (Grade 2, OCR).
- **Recovery range for Qwen on CommonsenseQA:** 57% to 85% with seed-averaged decoders (57.5% in Grade 2 OCR, 85.1% in Grade 1 flips). The paper's "58% to 85%" is from seed 0 (57.6%); single seeds span 54% to 86%.
- **Seed spread:** sd 0.05 to 0.86 points, the same size as on GSM8K.

### Clean braille

| Data | Gr. | Seeds 0 / 1 / 2 | Mean (sd) | Pipeline | Avg decoder minus pipeline | Seed 0 only | Noise-trained LoRA, 3 seeds | Avg decoder minus it | Clean-trained LoRA, seed 0 | Avg decoder minus it |
|---|---|---|---|---|---|---|---|---|---|---|
| GSM8K | 1 | 79.23 / 77.94 / 76.72 | 77.96 (1.26) | 81.50 | -3.5 [-4.5, -2.5] | -2.3 [-3.3, -1.3] | 86.02 | -8.1 [-10.0, -6.1] | 87.34 | -9.4 [-11.6, -7.2] |
| GSM8K | 2 | 79.98 / 80.44 / 79.53 | 79.98 (0.46) | 80.74 | -0.8 [-1.7, 0.2] n.s. | -0.8 [-1.9, 0.3] n.s. | 84.00 | -4.0 [-6.0, -2.0] | 87.26 | -7.3 [-9.4, -5.2] |
| CSQA | 1 | 67.98 / 67.73 / 67.90 | 67.87 (0.13) | 68.06 | -0.2 [-0.7, 0.3] n.s. | -0.1 [-0.6, 0.4] n.s. | 74.91 | -7.0 [-9.4, -4.7] | 73.79 | -5.9 [-8.3, -3.5] |
| CSQA | 2 | 68.06 / 68.14 / 67.90 | 68.03 (0.12) | 68.06 | -0.0 [-0.6, 0.5] n.s. | +0.0 [-0.6, 0.6] n.s. | 69.42 | -1.4 [-3.9, 1.1] n.s. | 70.35 | -2.3 [-5.2, 0.6] n.s. |

- **Clean cost against the pipeline (Qwen):** on GSM8K 3.5 points in Grade 1 (significant) and 0.8 in Grade 2 (not significant); none on CommonsenseQA. Reader seed 0 was the best of three on clean Grade 1 GSM8K (79.2 against 77.9 and 76.7), so the seed-0 figure of 2.3 understated the cost. The paper's "1.0 to 4.6 points below on GSM8K" still covers 3.5; the Llama cells (4.4 and 2.3 at 8192) have reader seed 0 only.
- **Against fine-tuning on clean braille:** the fine-tuned models lead by 4.0 to 9.4 points in three of four cells for both the noise-trained and the clean-trained LoRA, and Grade 2 CommonsenseQA is a tie for both. This matches the paper's statement that the decoder loses on clean English braille; the Grade 1 GSM8K gap to the noise-trained LoRA grows from 6.8 to 8.1 with three reader seeds.

### GSM8K under noise, for completeness (all at 8192)

Unchanged from the "Token limit" section: seed-averaged decoder minus seed-averaged LoRA is +8.1 [5.7, 10.4], +5.0 [2.8, 7.2], -1.7 [-3.9, 0.6] (Grade 1 flips, writing, OCR) and +12.7 [10.4, 14.9], +8.4 [6.1, 10.7], +1.5 [-0.5, 3.6] (Grade 2); recovery 39% to 61% on seed means.

### Not as planned

- Nothing was cut: the clean condition fit. GPU time for this part: 7.0 hours of the 15-hour budget (CommonsenseQA decoding 3.5, clean decoding 3.4, answering 0.2).
- Ten of sixteen decoding jobs show FAILED in Slurm from the vLLM teardown abort; every answering job found its inputs and completed, and all 20 answer files are full length.
- The Llama rows and the k=64 runs still rest on reader seed 0.
