# Chinese braille with cell damage (2026-12-23)

The damage-trained reader reads damaged Chinese braille with fewer character errors than the damage-trained LoRA in all ten test conditions, and the paired interval excludes zero in nine of them. On fully tone-marked braille with 10% OCR damage the reader is at 5.8% CER against 10.0% for the LoRA; on 10%-tone braille with 10% OCR damage the two are level (14.9 against 15.5, interval includes zero). Systems trained on clean braille do not survive damage: at 5% damage they are at 21 to 27% CER and at 10% at 44 to 54%.

## Setup

**Inputs.** Two tone bases of the same test sentences, each clean and with four damage settings, ten conditions in all.
- 10per: `data/zh/test.jsonl`, field `braille` (10% of tone cells kept), 2,000 sentences.
- fulltone: the corpus's own Full-Tone braille of the same sentences with the word spaces of the 10per braille put back (`exp/zh/lora/fulltone/data`, built by `scripts/zh_lora.py fulltone`). 1,832 of the 2,000 sentences align and only those are in the fulltone conditions. The Full-Tone corpus has no word spaces; restoring the 10per spaces keeps one spacing convention across both bases.
- Damage: `brltok.noise.braille_noise` on non-blank cells, profile writing (w) or ocr (o) at 5 or 10% of cells, word spaces never created or removed, seeded per (split, base, condition, sentence id). `scripts/zh_damage_inputs.py`, files `data/zh/damage/test_{10per,fulltone}_{clean,w5,w10,o5,o10}.jsonl` (rows keep `braille` and `braille_clean`).
- Dev: `data/zh/damage/dev_mixed.jsonl`, the 1,000 dev sentences once each, with a seeded base (555 10per, 445 fulltone), profile (flip, writing, ocr) and rate (0, 2, 5, 10%). All tuning uses this file only.

**Damage-trained reader** (`exp/zh/damage/reader`). The recipe of `exp/zh/reader` (6+6 layers, d 512, 50,000 steps of 96 sentences, seed 0) with `--train-noise 0.15`: each training sentence is, with probability 1/2 each, its fulltone or its 10per braille, then damaged by one draw of `brltok.noise.mixed_noiser` (profile from flip, writing, ocr; rate from U[0, 0.15]), seeded per (seed, step). 376,433 of the 505,866 training sentences have an aligned fulltone version; the others always use 10per. The final checkpoint is kept. The cell LM `exp/zh/cell_lm` is reused.

**Damage-trained LoRA** (`exp/zh/damage/lora_q1.7b`). The recipe of `exp/zh/lora/q1.7b_ascii_12k` (Qwen3-1.7B, Braille ASCII, 12,000 steps, seed 0) with the same `--train-noise 0.15` augmentation.

**Channel** (`brltok.zh.damage_tone_logp`, tests in `tests/test_zh_metrics.py`). One best-alignment pass over the observed cells and the candidate's full-tone braille (liblouis zhcn-g1 forward). A tone cell of the candidate is dropped with probability 1 - keep or kept; every cell that remains goes through the tables of `brltok.channel.Channel("mix", eps)`: deleted, read as another cell, or followed by an extra cell. The reader is told the tone convention of its input (keep 0.1 for 10per, a tuned value for fulltone) and never the damage profile or rate. A floor `miss` on damage events is optional. Chosen on dev from eps in {0.02, 0.05, 0.1}, floor in {none, -6}, fulltone keep in {0.9, 0.99}: eps 0.02, floor -6, keep 0.9. The twelve settings span 5.81 to 5.93% dev CER, so the choice is within noise.

**Scoring.** 64 candidates per sentence from the damage-trained reader. Score = s * reader + ch * channel + br * braille prior + llm * Qwen3-1.7B print prior. One weight set for all conditions, lowest CER on the mixed dev set: s 0.5, ch 0.25, br 0, llm 0.25 (dev CER 5.81; reader's top candidate alone 12.6). `scripts/zh_damage_eval.py tune`.

**Reference rows.** Clean-trained LoRA (`exp/zh/lora/q1.7b_ascii_12k`) and Vision-Braille mT5 on every condition (`scripts/zh_damage_ref.py`). Clean-trained reader (`exp/zh/reader`) through the unchanged pipeline with 16 candidates, the old tone channel and the weights it was tuned with (`exp/zh/eval_Qwen3-1.7B.json`: s 1, ch 1, br 0.1, llm 1); 16 rather than 64 candidates to save about 5 GPU-hours.

## Results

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

Against the clean-trained LoRA the reader is ahead in every condition (1.20 points on 10per clean, interval 0.50 to 1.75; 13 to 48 points under damage): `exp/zh/damage/ci_lora_clean.json`.

- **The reader keeps its lead under damage, and the lead is largest on tone-marked braille.** With every tone present the reader makes 42 to 64% fewer character errors than the LoRA in each condition (5.80 against 10.00 at 10% OCR damage). With 10% of tones the gap is 2.7 to 4.3 points up to 5% OCR and 10% writing damage and closes at 10% OCR damage.
- **Tone marks make damaged braille much easier to read.** The reader's CER at 10% damage is 3.9 (writing) and 5.8 (OCR) on fulltone braille against 11.6 and 14.9 on 10per braille. The sentence sets differ (1,832 against 2,000), so compare the pattern, not the exact numbers.
- **Channel and print prior do the work; the proposer alone is weak.** The top candidate of the damage-trained reader is at 9.2% on clean 10per braille; rescoring brings it to 3.2%, within 0.8 to 1.8 points of the beam's ceiling in every condition.
- **The damage channel adds nothing over the old tone channel here.** Replacing `tone_logp` (fixed -6 penalty per unexplained cell) by the damage channel changes test CER by at most 0.04 points, and the dev choice keeps the -6 floor. The candidates come from a reader that has already absorbed the damage, so they differ in characters and tones, which both channels judge the same way; the damaged cells are shared by all candidates of a sentence.
- **The braille prior gets weight 0** on the mixed dev set, as in the clean track where it added 0.07 points.
- **Damage training costs accuracy on clean braille.** Reader: 3.16 against 2.87 (clean-trained, 16 candidates) and 2.50 (clean-trained, 64 candidates, `exp/zh/beam/k64`). LoRA: 6.72 against 4.36. Both models had the same number of steps as their clean versions while learning two tone conventions and damage.
- **Training on clean braille does not transfer to damaged braille.** Both clean-trained systems go from 3 to 4% to 21 to 27% CER at 5% damage and 44 to 54% at 10%.

## Cost

Candidate generation dominates the reader's cost: per test condition the 64-candidate beam takes 2,250 to 3,080 s, the print prior 30 to 64 s, liblouis and the cell LM 12 to 14 s. The damage channel takes 7 to 9 s per condition for about 128,000 candidates on 8 CPU processes (0.7 ms per call single-threaded for a 190-cell sentence, measured locally); the whole twelve-setting dev grid, 768,000 calls plus weight search, took 56 s. 64 candidates fit the budget, so nothing was reduced for the main rows.

GPU time: 13.0 h. Reader training 1.2, LoRA training 1.5, reader beams 8.1 (dev 0.4, ten test conditions 7.7), clean-trained reader with 16 candidates 1.6, LoRA evaluation 0.1, clean-trained LoRA and mT5 reference rows 0.5. Tuning, intervals and tests ran on CPU.

## Per-sentence outputs

All `{id, gold, hyp}`, one file per condition `<cond>` in `{10per,fulltone}_{clean,w5,w10,o5,o10}`, under `exp/zh/damage/`:
- `ours/test_<cond>.jsonl`: damage-trained reader + channel + priors (the main row)
- `ours_reader_top/test_<cond>.jsonl`: its top candidate alone
- `ours_tone_channel/test_<cond>.jsonl`: with the old tone channel
- `lora_q1.7b/test_<cond>.jsonl`: damage-trained LoRA
- `ref_lora_clean/test_<cond>.jsonl`: clean-trained LoRA
- `reader_clean_k16/test_<cond>.jsonl`: clean-trained reader pipeline
- `ref_vb_mt5/test_<cond>.jsonl`: Vision-Braille mT5
- Input braille per sentence and condition: `data/zh/damage/test_<cond>.jsonl` (`braille`, `braille_clean`), also the `braille` field of `exp/zh/damage/reader/k64/features/test_<cond>_Qwen3-1.7B.jsonl` with all candidates and scores.
- Summaries: `ours/eval.json` (channel grid, weights, every ablation, dev breakdown), `table.json`, `ci.json`, `ci_lora_clean.json`, `reader_clean_k16/eval.json`, `lora_q1.7b/test.json`, `STATE.md` (job ids).

## Commands

```
python scripts/zh_train.py --task reader --out exp/zh/damage/reader --seed 0 --train-noise 0.15
python scripts/zh_lora.py train --format ascii --out exp/zh/damage/lora_q1.7b --steps 12000 --seed 0 --train-noise 0.15
python scripts/zh_damage_inputs.py --out data/zh/damage
bash scripts/zh_damage_submit.sh <reader job> <lora job>     # everything below, chained
python scripts/zh_features.py --split {dev,test} --conds <conds> --k 64 --out exp/zh/damage/reader/k64/features --reader exp/zh/damage/reader/model.pt --cell-lm exp/zh/cell_lm/model.pt --meta-tag <tag>
python scripts/zh_damage_eval.py tune --dir exp/zh/damage/reader/k64/features --name ours --tests <conds>
python scripts/zh_lora.py eval --run exp/zh/damage/lora_q1.7b --split test --conds <conds>
python scripts/zh_features.py --split test --conds <conds> --k 16 --out exp/zh/damage/reader_clean/k16/features --reader exp/zh/reader/model.pt --cell-lm exp/zh/cell_lm/model.pt --meta-tag <base>
python scripts/zh_damage_eval.py fixed --dir exp/zh/damage/reader_clean/k16/features --name reader_clean_k16 --tests <conds> --weights-from exp/zh/eval_Qwen3-1.7B.json
python scripts/zh_damage_eval.py table --tests <conds> --system ours=exp/zh/damage/ours/ ...
python scripts/zh_lora.py ci --no-bleu --cond <cond>=exp/zh/damage/ours/test_<cond>.jsonl ... --system lora_damage=exp/zh/damage/lora_q1.7b --out exp/zh/damage/ci.json
```

Commits: 25a6d05 (training flags; both training jobs ran at this commit), 1fc9e79 (inputs and reference rows), bbdef84 (channel, tests, chain; beams and LoRA evaluation ran here), b04fab4 (evaluation fix; tuning, table and intervals ran here). Slurm jobs 680780 to 680851; each result file stores its command, commit and job id.

## Caveats

- One seed for each trained model, one 2,000-sentence test sample.
- The damage is simulated. The OCR profile's event mix was measured with a real recognizer on real page photos (the Angelina set, `brltok/noise.py`); the writing profile's weights are assumptions. Neither was measured on Chinese braille.
- Training and test damage come from the same generators, for the reader and the LoRA alike. The test rates (5, 10%) lie inside the training range (0 to 15%).
- The fulltone conditions cover the 1,832 sentences whose Full-Tone braille aligns with the 10per braille; the 10per conditions cover all 2,000.
- The clean-trained reader row uses 16 candidates; its clean 10per number at 64 candidates is 2.50.
- Vision-Braille mT5 was trained on clean 10per braille only, so its fulltone and damage columns are outside its training conditions.
- During beam search the reader shares the GPU with the vLLM scorer; the logs show allocator out-of-memory warnings that were retried, and four candidate jobs ended with a nonzero exit at interpreter teardown after writing everything. Every output file is complete (2,000 or 1,832 rows per test condition, 1,000 dev rows).
- The reader's model selection uses no damaged dev data: the final checkpoint is kept. Its greedy CER on clean 10per dev sentences was 10.1% at the end of training.
- A dev-only dry run of the tuning stage (job 681160, `exp/zh/damage/preview_dev`) stopped with an error after printing the dev numbers, which match the final run; it produced no results and the cause is fixed in b04fab4.
