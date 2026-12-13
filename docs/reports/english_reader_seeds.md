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
