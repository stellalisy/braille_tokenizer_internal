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
