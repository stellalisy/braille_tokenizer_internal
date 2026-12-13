# Phase E: plain LoRA baseline for Chinese braille (2026-12-12)

A plain LoRA trained on the same data is a strong baseline, and at 8B it ties our reader on tone-dropped braille. With Qwen3-1.7B the LoRA reaches 4.4% CER at 10% tones kept, against 2.9% for our reader with the same model as print prior. With Qwen3-8B the LoRA reaches 2.9%, against 2.8% for our reader with the 8B prior, and the difference is not significant. Both LoRAs are far ahead of the released Vision-Braille models (25.6% and 33.6% CER). Our reader stays ahead when every tone is present. The LoRA is about 20 times faster per sentence.

## Results

Same 2,000 test sentences and scoring as `docs/reports/chinese.md` (CER and character BLEU-4 after `norm_zh`). 95% bootstrap intervals over sentences (`brltok/bootstrap.py`, 10,000 resamples for CER, 1,000 for BLEU). The difference is LoRA minus ours, paired over sentences; positive means our reader is better.

Size-matched pair 1, Qwen3-1.7B:

| Tones kept | System | CER (%) | BLEU-4 | Exact sentences (%) | CER difference, LoRA minus ours |
|---|---|---|---|---|---|
| 10% | Ours, 1.7B prior | 2.87 [2.47, 3.33] | 94.77 [94.31, 95.16] | 62.3 | |
| 10% | LoRA 1.7B | 4.36 [4.00, 4.76] | 92.08 [91.57, 92.53] | 46.9 | +1.49 [1.09, 1.83] |
| 0% | Ours, 1.7B prior | 2.94 [2.55, 3.40] | 94.62 [94.16, 95.01] | 61.1 | |
| 0% | LoRA 1.7B | 4.38 [4.02, 4.78] | 92.03 [91.52, 92.48] | 46.7 | +1.44 [1.04, 1.78] |
| 100% (1,832 sentences) | Ours, 1.7B prior | 1.51 [1.33, 1.71] | 96.85 [96.52, 97.17] | 72.9 | |
| 100% (1,832 sentences) | LoRA 1.7B | 3.78 [3.53, 4.05] | 92.75 [92.29, 93.22] | 49.9 | +2.27 [2.01, 2.54] |

Size-matched pair 2, Qwen3-8B (the base of Vision-Braille v2):

| Tones kept | System | CER (%) | BLEU-4 | Exact sentences (%) | CER difference, LoRA minus ours |
|---|---|---|---|---|---|
| 10% | Ours, 8B prior | 2.80 [2.41, 3.26] | 94.88 [94.40, 95.29] | 63.9 | |
| 10% | LoRA 8B | 2.93 [2.70, 3.18] | 94.44 [94.03, 94.80] | 58.0 | +0.13 [-0.27, 0.46], p = 0.48 |
| 0% | Ours, 8B prior | 2.87 [2.48, 3.33] | 94.74 [94.26, 95.14] | 62.8 | |
| 0% | LoRA 8B | 2.95 [2.72, 3.20] | 94.40 [93.98, 94.77] | 57.5 | +0.08 [-0.31, 0.42], p = 0.63 |
| 100% (1,832 sentences) | Ours, 8B prior | 1.44 [1.26, 1.64] | 96.99 [96.67, 97.32] | 75.0 | |
| 100% (1,832 sentences) | LoRA 8B | 2.50 [2.28, 2.77] | 95.19 [94.80, 95.55] | 61.1 | +1.06 [0.81, 1.34] |

- **At 1.7B our reader makes a third fewer character errors than the LoRA** (2.87 vs 4.36 CER at 10% tones) and the paired interval excludes zero in every tone condition.
- **At 8B the two are tied on tone-dropped braille.** CER differs by 0.13 points at 10% tones and 0.08 at 0%, both intervals include zero. Our reader gets more sentences exactly right (63.9% vs 58.0%).
- **On dev the 8B LoRA is ahead:** 2.97 CER against 3.52 for our reader with the 8B prior, on the same 1,000 dev sentences. The 1.7B LoRA has 4.90 against 3.57.
- **The larger prior barely helps our reader** (2.87 to 2.80 CER). Its errors are bounded by the reader's beam: the correct sentence is among the 16 candidates for 73.6% of test sentences, and the best candidate in the beam has 2.1% CER. The LoRA gains a third from the larger model (4.36 to 2.93).
- **With every tone present our reader is ahead at both sizes** (1.44 vs 2.50 CER at 8B). Neither system was trained on full-tone braille.
- **Both LoRAs beat the released Vision-Braille models by a wide margin** on the same sentences (mT5 25.6 CER, Qwen3-8B 33.6 CER), so most of the gap reported in `chinese.md` comes from training on this corpus's braille, and a plain fine-tune closes it.

## Cost

| System | Training (one H200) | Trained parameters | Inference per sentence |
|---|---|---|---|
| LoRA 1.7B, 12,000 steps | 1.3 GPU-hours | 17.4M | 0.014 s |
| LoRA 8B, 12,000 steps | 2.7 GPU-hours | 43.6M | 0.019 s |
| Ours, 1.7B prior | 1.3 GPU-hours (reader 1.2, braille prior 0.1) | 50.5M reader plus the cell LM | 0.40 s |
| Ours, 8B prior | same models, no retraining | same | 0.40 s |

LoRA inference is greedy decoding in batches of 48 and excludes model loading. Our reader's time is the whole candidate-scoring job divided by its sentences (1,585 s and 1,588 s for 4,000 test sentences; beam of 16, liblouis forward translation, cell LM, LLM scoring) and includes model loading, so it is an upper bound. Weight tuning for our reader takes under a minute on CPU.

## Setup

**Training data.** The same 505,866 training sentences and the same braille our reader was trained on: the corpus's own 10%-tone braille with word spaces (`data/zh/train.jsonl`, field `braille`), unchanged. No tone rate is drawn per example, because the reader was not trained that way either. In our dev and test sentences this braille keeps 9% of the tone cells (4,915 of 57,378 on test). The LoRA sees 384,000 sampled sentences in 12,000 steps of 32 (under one pass); the reader saw 4.8 million (50,000 steps of 96).

**Model.** Plain LoRA as `scripts/phasec_train.py --mode plain`: all layers, all attention and MLP projections, r 16, alpha 32, lr 2e-4, warmup 100 steps then cosine, seed 0. Qwen3-1.7B revision 70d244cc, Qwen3-8B revision b968826d. One user turn ("把下面的中文盲文转写成汉字，只输出汉字。" followed by the braille), thinking off, target the Chinese sentence, greedy decoding.

**Input format.** Braille ASCII, one character per cell. The stock tokenizer spends 0.8 tokens per cell on Braille ASCII and 2.3 on Unicode braille, where each cell splits into byte pieces. Both were trained for 3,000 steps on Qwen3-1.7B and compared on the 1,000 dev sentences:

| Format, 3,000 steps | Dev CER | Test CER at 10% tones |
|---|---|---|
| Braille ASCII | 12.42 | 12.07 |
| Unicode braille | 16.80 | 15.60 |

The pinyin-like transliteration was not run.

**Training length.** Dev CER on the first 200 dev sentences during the 12,000-step runs:

| Step | 1k | 2k | 3k | 4k | 5k | 6k | 7k | 8k | 9k | 10k | 11k | 12k |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LoRA 1.7B | 18.1 | 11.2 | 8.2 | 10.8 | 8.8 | 8.6 | 7.9 | 7.8 | 7.6 | 7.2 | 7.1 | 7.2 |
| LoRA 8B | 9.7 | 5.5 | 4.9 | 5.1 | 3.8 | 4.1 | 7.5 | 3.1 | 3.3 | 2.8 | 2.9 | 2.7 |

A separate 3,000-step run of the 1.7B LoRA (the English recipe) stops at 12.4 dev CER, so 3,000 steps is not enough here. Both 12,000-step runs are flat over the last 2,000 steps, where the cosine schedule has brought the learning rate near zero. 12,000 steps was the cap; a longer schedule was not tried.

**Our reader with the 8B prior.** Same reader, cell LM and beams as `chinese.md` (the candidate lists are identical for all 2,000 test sentences); only the print prior changes to Qwen3-8B. Weights tuned on dev as before: s 0.5, tone channel 0.5, braille prior 0.1, LLM 0.5.

**100% tones.** The corpus's Full-Tone release has no word spaces and covers 1,832 of our 2,000 test sentences. `scripts/zh_lora.py fulltone` puts the word spaces of our 10%-tone braille back into it (all 1,832 align), so the input differs from the training braille only in its tones. Our reader uses the weights tuned on the 10%-tone dev set.

## Caveats

- One seed per system, one 2,000-sentence test sample.
- Dev curves use 200 sentences; the format and run choices use the full 1,000.
- The timing of our reader includes model loading and the LoRA's does not.

## Runs

`exp/zh/lora/q1.7b_ascii_12k`, `q8b_ascii_12k`, `q1.7b_ascii_3k`, `q1.7b_unicode_3k` (training log, dev and test results, per-sentence outputs); `exp/zh/lora/ci_1.7b.json`, `ci_8b.json` (intervals); `exp/zh/eval_Qwen3-8B.json` and `exp/zh/test_*_Qwen3-8B_*.jsonl` (our reader, 8B prior); `exp/zh/lora/fulltone/` (100%-tone data, features and results). Each result file holds its command, git commit and Slurm job. Code at commit 06173ba; tests in `tests/test_zh_lora.py`.

```
python scripts/zh_lora.py train --format ascii --out exp/zh/lora/q1.7b_ascii_12k --steps 12000 --eval-every 1000
python scripts/zh_lora.py train --format ascii --out exp/zh/lora/q1.7b_ascii_3k --steps 3000 --eval-every 500
python scripts/zh_lora.py train --format unicode --out exp/zh/lora/q1.7b_unicode_3k --steps 3000 --eval-every 500
python scripts/zh_lora.py train --format ascii --model Qwen/Qwen3-8B --revision b968826d9c46dd6066d109eabc6255188de91218 --max-tokens 5000 --out exp/zh/lora/q8b_ascii_12k --steps 12000 --eval-every 1000
python scripts/zh_lora.py fulltone
python scripts/zh_lora.py eval --run exp/zh/lora/<run> --split dev --conds 10per
python scripts/zh_lora.py eval --run exp/zh/lora/<run> --split test
python scripts/zh_features.py --split {dev,test} --llm Qwen/Qwen3-8B --llm-revision b968826d9c46dd6066d109eabc6255188de91218
python scripts/zh_eval.py --llm Qwen3-8B
python scripts/zh_features.py --split test --conds 10per --data exp/zh/lora/fulltone/data --out exp/zh/lora/fulltone/features [--llm ...]
python scripts/zh_eval.py --dir exp/zh/lora/fulltone/features --conds 10per [--llm Qwen3-8B]
python scripts/zh_lora.py ci --cond 10per=<ours 10per jsonl> --cond notone=<ours notone jsonl> --cond fulltone=<ours fulltone jsonl> --system lora=exp/zh/lora/<run> --out exp/zh/lora/ci_<size>.json
```

**GPU time:** 6.8 h. LoRA training 5.2 (1.7B 12k 1.4, 1.7B 3k 0.4, Unicode 3k 0.7, 8B 12k 2.7), our reader with the 8B prior and the 100%-tone sets 1.1, evaluation 0.2, debug runs 0.3. The first 8B-prior job aborted in vLLM teardown after its feature files were complete; the remaining steps ran in a second job.

## Wider beam (2026-12-12)

A wider candidate beam lifts our reader past the 8B LoRA. With 64 candidates and the Qwen3-8B prior the reader reaches 2.38% CER at 10% tones kept against 2.93% for the 8B LoRA, and the paired interval excludes zero. The cost is beam search time, which doubles with each doubling of the beam: 1.55 s per sentence at beam 64 against 0.02 s for the LoRA.

What the beam contains (no prior involved; test CER of the best candidate in the beam):

| Beam | Correct sentence in beam, dev 10% / 0% tones | Correct sentence in beam, test 10% / 0% tones | Best candidate CER, test 10% / 0% tones | Inference per sentence |
|---|---|---|---|---|
| 16 | 76.9 / 75.5 | 73.6 / 72.7 | 2.12 / 2.19 | 0.40 s |
| 32 | 80.2 / 79.1 | 77.1 / 76.3 | 1.80 / 1.80 | 0.78 s |
| 64 | 83.0 / 82.2 | 80.2 / 79.7 | 1.51 / 1.52 | 1.55 s |

Inference time is the whole candidate job divided by its sentences, as in the cost table above. Beam search is nearly all of it: rescoring the beam-64 candidates of 2,000 sentences with the 8B prior takes under 2 minutes.

Full model (reader, tone channel, braille prior, print prior), weights tuned on dev for each beam and prior:

| Prior | Beam | Dev CER, 10% / 0% tones | Test CER, 10% tones | Test CER, 0% tones | Test BLEU-4, 10% / 0% tones |
|---|---|---|---|---|---|
| 1.7B | 16 | 3.57 / 3.66 | 2.87 [2.47, 3.33] | 2.94 [2.55, 3.40] | 94.77 / 94.62 |
| 1.7B | 32 | 2.79 / 2.89 | 2.62 [2.26, 3.07] | 2.69 [2.33, 3.14] | 95.17 / 95.02 |
| 1.7B | 64 | 2.69 / 2.77 | 2.50 [2.14, 2.94] | 2.56 [2.20, 3.00] | 95.44 / 95.32 |
| 8B | 16 | 3.52 / 3.60 | 2.80 [2.41, 3.26] | 2.87 [2.48, 3.33] | 94.88 / 94.74 |
| 8B | 32 | 2.73 / 2.79 | 2.54 [2.17, 2.98] | 2.60 [2.24, 3.05] | 95.33 / 95.20 |
| 8B | 64 | 2.61 / 2.64 | 2.38 [2.02, 2.82] | 2.48 [2.12, 2.92] | 95.65 / 95.45 |

Dev picks beam 64 for both priors. Paired CER differences on test (positive means the wider-beam reader is better):

| Prior | Beam | Tones kept | Size-matched LoRA minus ours | Beam 16 minus ours |
|---|---|---|---|---|
| 1.7B | 32 | 10% | +1.74 [1.35, 2.06] | +0.25 [0.16, 0.36] |
| 1.7B | 32 | 0% | +1.69 [1.30, 2.01] | +0.25 [0.17, 0.36] |
| 1.7B | 64 | 10% | +1.86 [1.47, 2.18] | +0.37 [0.28, 0.49] |
| 1.7B | 64 | 0% | +1.82 [1.43, 2.14] | +0.38 [0.29, 0.50] |
| 8B | 32 | 10% | +0.39 [0.01, 0.71], p = 0.04 | +0.26 [0.18, 0.38] |
| 8B | 32 | 0% | +0.35 [-0.03, 0.66], p = 0.07 | +0.27 [0.18, 0.38] |
| 8B | 64 | 10% | +0.55 [0.17, 0.86], p = 0.006 | +0.42 [0.32, 0.54] |
| 8B | 64 | 0% | +0.47 [0.09, 0.79], p = 0.02 | +0.39 [0.29, 0.51] |

- **Beam 64 beats the 8B LoRA at both tone rates** (2.38 vs 2.93 and 2.48 vs 2.95 CER). On dev the order also flips: 2.61 for the reader against 2.97 for the LoRA, where beam 16 had 3.52.
- **Each doubling of the beam helps, and the gain has not stopped at 64.** The best candidate in the beam still has 1.5% CER, about 0.9 points below what the priors pick.
- **The wider beam helps more than the larger prior.** At beam 64 the 1.7B prior gives 2.50 CER, below the 8B prior at beam 16 (2.80).
- **Dev gains are larger than test gains** (3.57 to 2.69 on dev, 2.87 to 2.50 on test, 1.7B prior). We did not look into why.
- **The LoRA remains about 80 times faster** than the reader at beam 64.

The 100%-tone set was not rerun at the wider beams. During beam search the reader shares the GPU with the vLLM scorer and the logs show allocator out-of-memory warnings that were retried; every output file is complete.

Runs: `exp/zh/beam/k32`, `exp/zh/beam/k64` (candidate features, `eval_Qwen3-{1.7B,8B}.json`, per-sentence test outputs), `exp/zh/beam/ci_k{32,64}_{1.7b,8b}.json`. `scripts/zh_rescore.py` (commit d1befdd) swaps the print prior in a candidate file so the beam runs once per beam size.

```
python scripts/zh_features.py --split {dev,test} --k {32,64} --out exp/zh/beam/k{32,64}/features
python scripts/zh_rescore.py --dir exp/zh/beam/k{32,64}/features --split {dev,test} --llm Qwen/Qwen3-8B --llm-revision b968826d9c46dd6066d109eabc6255188de91218
python scripts/zh_eval.py --dir exp/zh/beam/k{32,64}/features --llm {Qwen3-1.7B,Qwen3-8B}
python scripts/zh_lora.py ci --cond 10per=<beam k jsonl> --cond notone=<beam k jsonl> --system lora=exp/zh/lora/<run> --system k16=exp/zh/beam/k16_<size> --out exp/zh/beam/ci_k<k>_<size>.json
```

**GPU time:** 4.1 h (beam 32: dev 0.5, test 0.9; beam 64: dev 0.9, test 1.8). Tuning and intervals ran on CPU.

## LoRA training seeds (2026-12-12)

The LoRA results do not depend on the training seed, and every comparison above holds against the seed-averaged LoRA. Over three seeds the test CER at 10% tones kept is 4.35 ± 0.04 for the 1.7B LoRA and 2.90 ± 0.03 for the 8B LoRA. At beam 64 our reader with the 8B prior stays significantly ahead of the seed-averaged 8B LoRA (2.38 vs 2.90 CER, difference 0.52 [0.12, 0.85]); at beam 16 the two remain tied.

Seeds 1 and 2 use the seed 0 recipe unchanged (Braille ASCII, 12,000 steps); the seed sets the LoRA initialisation and the batch order. CER (%) per seed, mean and sample standard deviation:

| LoRA | Set | Seed 0 | Seed 1 | Seed 2 | Mean ± std |
|---|---|---|---|---|---|
| 1.7B | Test, 10% tones | 4.36 | 4.39 | 4.31 | 4.35 ± 0.04 |
| 1.7B | Test, 0% tones | 4.38 | 4.45 | 4.40 | 4.41 ± 0.04 |
| 1.7B | Dev (1,000), 10% tones | 4.90 | 4.49 | 4.37 | 4.59 ± 0.28 |
| 8B | Test, 10% tones | 2.93 | 2.88 | 2.90 | 2.90 ± 0.03 |
| 8B | Test, 0% tones | 2.95 | 2.90 | 2.91 | 2.92 ± 0.03 |
| 8B | Dev (1,000), 10% tones | 2.97 | 2.97 | 2.96 | 2.97 ± 0.01 |

Test BLEU-4 at 10% tones is 92.08, 92.09, 92.09 for the 1.7B seeds and 94.44, 94.56, 94.48 for the 8B seeds.

Our reader against the seed-averaged LoRA, same size of prior, 2,000 test sentences. For the average, each sentence's edit distance is the mean of its edit distances under the three seeds, and the denominator is the reference length, which is the same for every seed. The averaged CER therefore equals the mean of the three per-seed CERs. The paired interval resamples sentences (10,000 resamples) with the averaged LoRA errors and our reader's errors; positive means our reader is better. Our reader is one run.

| Prior | Beam | Tones kept | Ours | LoRA, 3-seed average | LoRA minus ours |
|---|---|---|---|---|---|
| 1.7B | 16 | 10% | 2.87 [2.47, 3.33] | 4.35 [4.02, 4.74] | +1.48 [1.10, 1.80] |
| 1.7B | 16 | 0% | 2.94 [2.55, 3.40] | 4.41 [4.06, 4.80] | +1.47 [1.08, 1.79] |
| 1.7B | 64 | 10% | 2.50 [2.14, 2.94] | 4.35 [4.02, 4.74] | +1.85 [1.48, 2.15] |
| 1.7B | 64 | 0% | 2.56 [2.20, 3.00] | 4.41 [4.06, 4.80] | +1.85 [1.47, 2.15] |
| 8B | 16 | 10% | 2.80 [2.41, 3.26] | 2.90 [2.69, 3.13] | +0.10 [-0.32, 0.45], p = 0.58 |
| 8B | 16 | 0% | 2.87 [2.48, 3.33] | 2.92 [2.71, 3.15] | +0.05 [-0.37, 0.40], p = 0.75 |
| 8B | 64 | 10% | 2.38 [2.02, 2.82] | 2.90 [2.69, 3.13] | +0.52 [0.12, 0.85], p = 0.014 |
| 8B | 64 | 0% | 2.48 [2.12, 2.92] | 2.92 [2.71, 3.15] | +0.44 [0.04, 0.77], p = 0.037 |

- **Seed variation is small next to every gap reported here:** 0.03 to 0.04 CER points on test.
- **The 8B result at beam 64 stays significant** at both tone rates, with slightly wider intervals than against seed 0 alone (lower ends 0.12 and 0.04).
- **Dev varies more for the 1.7B LoRA** (4.90, 4.49, 4.37) than test does.

The intervals cover test-sentence sampling and, through the average, LoRA seed variation. They do not cover the seed of our reader, which was trained once.

Runs: `exp/zh/lora/q1.7b_ascii_12k_s{1,2}`, `q8b_ascii_12k_s{1,2}`; intervals in `exp/zh/lora/ci_seeds_k{16,64}_{1.7b,8b}.json`. Seed averaging in `scripts/zh_lora.py ci` at commit 932cde3.

```
python scripts/zh_lora.py train --format ascii --seed {1,2} --out exp/zh/lora/q1.7b_ascii_12k_s{1,2} --steps 12000 --eval-every 1000
python scripts/zh_lora.py train --format ascii --seed {1,2} --model Qwen/Qwen3-8B --revision b968826d9c46dd6066d109eabc6255188de91218 --max-tokens 5000 --out exp/zh/lora/q8b_ascii_12k_s{1,2} --steps 12000 --eval-every 1000
python scripts/zh_lora.py eval --run exp/zh/lora/<run> --split dev --conds 10per
python scripts/zh_lora.py eval --run exp/zh/lora/<run> --split test --conds 10per,notone
python scripts/zh_lora.py ci --no-bleu --cond 10per=<ours jsonl> --cond notone=<ours jsonl> --system lora3=<seed 0 run>,<seed 1 run>,<seed 2 run> --out exp/zh/lora/ci_seeds_k<beam>_<size>.json
```

**GPU time:** 8.3 h (1.7B LoRA 1.4 per seed, 8B LoRA 2.7 per seed, evaluation 0.1).

## Seeds of our reader (2026-12-13)

With our reader retrained under two more seeds, its lead over the 8B LoRA at beam 64 is no longer significant at the 5% level. The seed-averaged reader is 0.38 CER ahead of the seed-averaged 8B LoRA at both tone rates, with intervals that just include zero (p = 0.07). The lead at 1.7B is unchanged.

**What was reseeded.** The reader (50,000 steps) and the braille cell LM (20,000 steps) were retrained with seeds 1 and 2, same recipe as seed 0, only `--seed` changed. The seed sets the initialisation and the batch order. The 64-candidate beam was rerun on dev and test for each seed, the candidates were rescored with the 8B prior, and the four weights were re-tuned on dev for each seed and prior with the same grid (`scripts/zh_eval.py`). The tone channel has no trained parameters and its keep rate (0.1) was kept. Seed 0 outputs are untouched. Beam 16 was not rerun: the top 16 of a 64-wide beam are not the candidates of a 16-wide beam.

Reader alone and what the beam contains (no print prior):

| Reader seed | Greedy dev CER (300 sentences, in training) | Top reading, test 10% / 0% tones | Correct sentence in beam, test 10% / 0% tones | Best candidate CER, test 10% / 0% tones | Cell LM dev bits per cell |
|---|---|---|---|---|---|
| 0 | 5.16 | 4.64 / 4.76 | 80.2 / 79.7 | 1.51 / 1.52 | 2.247 |
| 1 | 4.70 | 5.18 / 5.32 | 80.0 / 79.2 | 1.50 / 1.54 | 2.235 |
| 2 | 4.89 | 4.68 / 4.74 | 79.8 / 78.8 | 1.51 / 1.56 | 2.248 |

Full model at beam 64, CER (%), weights tuned on dev per seed:

| Prior | Tones kept | Dev, seeds 0 / 1 / 2 | Test, seeds 0 / 1 / 2 | Test mean ± std |
|---|---|---|---|---|
| 1.7B | 10% | 2.69 / 3.08 / 2.79 | 2.50 / 2.69 / 2.53 | 2.57 ± 0.10 |
| 1.7B | 0% | 2.77 / 3.24 / 2.83 | 2.56 / 2.71 / 2.59 | 2.62 ± 0.08 |
| 8B | 10% | 2.61 / 2.99 / 2.69 | 2.38 / 2.70 / 2.49 | 2.52 ± 0.16 |
| 8B | 0% | 2.64 / 3.11 / 2.71 | 2.48 / 2.60 / 2.56 | 2.55 ± 0.06 |

Seed-averaged reader against seed-averaged LoRA, size-matched, 2,000 test sentences, paired bootstrap with 10,000 resamples and seed 0 (positive means our reader is better):

| Prior | Tones kept | Ours, 3-seed average | LoRA, 3-seed average | LoRA minus ours | Seed-0 reader, for reference |
|---|---|---|---|---|---|
| 1.7B | 10% | 2.57 [2.19, 3.02] | 4.35 [4.02, 4.74] | +1.78 [1.40, 2.09] | +1.85 [1.48, 2.15] |
| 1.7B | 0% | 2.62 [2.25, 3.07] | 4.41 [4.06, 4.80] | +1.79 [1.40, 2.10] | +1.85 [1.47, 2.15] |
| 8B | 10% | 2.52 [2.13, 2.98] | 2.90 [2.69, 3.13] | +0.38 [-0.04, 0.73], p = 0.07 | +0.52 [0.12, 0.85] |
| 8B | 0% | 2.55 [2.17, 2.99] | 2.92 [2.71, 3.15] | +0.38 [-0.03, 0.72], p = 0.07 | +0.44 [0.04, 0.77] |

- **8B: a lead of 0.38 CER that is not significant.** Seed 0 was the best of the three reader seeds at 8B (2.38 against 2.70 and 2.49 at 10% tones), so the earlier +0.52 was partly a lucky seed. Every reader seed is still numerically ahead of every 8B LoRA seed (worst reader 2.70, best LoRA 2.88).
- **1.7B: the lead holds** at about 1.8 CER, a 41% relative reduction, with intervals far from zero.
- **Our reader varies more across seeds than the LoRA** (std 0.06 to 0.16 against 0.03 to 0.04). Seed 1 is the weakest on dev and on test at both priors.
- **The beam itself does not vary:** the correct sentence is in the beam for 79.8 to 80.2% of test sentences and the best candidate has 1.50 to 1.51% CER in all three seeds. The seed differences come from ranking, not from what the beam contains.
- **Exact match** stays well ahead: 66.8 for the seed-averaged reader against 57.8 for the 8B LoRA, 64.8 against 46.9 at 1.7B.
- **The interval** treats the three seeds as fixed and resamples sentences; with three seeds per side the across-seed spread itself is only roughly known.

As before, the reader shares the GPU with the vLLM scorer during beam search and the logs show allocator out-of-memory warnings that were retried (18 to 28 per job); every output file is complete (2,000 test and 1,000 dev sentences per condition).

Runs: `exp/zh/seeds/s{1,2}/reader`, `cell_lm`, `k64/features`, `k64/eval_Qwen3-{1.7B,8B}.json`, per-sentence test outputs in `k64/`; intervals in `exp/zh/seeds/ci_k64_{1.7b,8b}.json`. Jobs 625432 to 625442. Code at commit dc9698d: `scripts/zh_reader_seeds_submit.sh`, `scripts/zh_reader_seed_beam.sh`; `scripts/zh_lora.py ci` now accepts several files for our reader (`--cond cond=file1,file2,...`), tested in `tests/test_zh_lora.py`.

```
bash scripts/zh_reader_seeds_submit.sh "1 2"
# per seed s:
python scripts/zh_train.py --task reader --out exp/zh/seeds/s$s/reader --seed $s
python scripts/zh_train.py --task cell_lm --out exp/zh/seeds/s$s/cell_lm --steps 20000 --batch 64 --lr 3e-4 --eval-every 2000 --seed $s
python scripts/zh_features.py --split {dev,test} --k 64 --out exp/zh/seeds/s$s/k64/features --reader exp/zh/seeds/s$s/reader/model.pt --cell-lm exp/zh/seeds/s$s/cell_lm/model.pt
python scripts/zh_rescore.py --dir exp/zh/seeds/s$s/k64/features --split {dev,test} --llm Qwen/Qwen3-8B --llm-revision b968826d9c46dd6066d109eabc6255188de91218
python scripts/zh_eval.py --dir exp/zh/seeds/s$s/k64/features --llm {Qwen3-1.7B,Qwen3-8B}
python scripts/zh_lora.py ci --no-bleu --cond 10per=<seed 0 jsonl>,<seed 1 jsonl>,<seed 2 jsonl> --cond notone=<same for notone> --system lora3=<seed 0 run>,<seed 1 run>,<seed 2 run> --system lora_s0=<seed 0 run> --out exp/zh/seeds/ci_k64_<size>.json
```

**GPU time:** 8.1 h (reader 1.2 per seed, cell LM 0.1 per seed, beam 64 with both priors 0.9 dev and 1.8 test per seed). Tuning and intervals ran on CPU.
