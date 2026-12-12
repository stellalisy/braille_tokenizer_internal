# English decoder with a wider candidate list (2026-12-12)

Question: does giving the noisy-channel decoder (revision 3, joint decoding) 32 or 64 candidates per braille word instead of 16 help, as it did for Chinese?

Answer: yes on dev words and on the one test QA cell we could afford; on photos the gain is small and not consistent.

Setup: Qwen3-1.7B (revision 70d244cc) as print prior and answerer; liblouis 3.32.0; weights retuned on the dev tune split for each k; seeds as in `scripts/nc_dev.py`. k=16 outputs were not overwritten (new directories `dev_k{32,64}`, `inputs_qwen_k64`, `qa_qwen_k64`, `realimg_k{32,64}` under `exp/nc/g{1,2}`). 6.4 GPU-hours of an 8-hour budget.

Commands:
- `python scripts/nc_dev.py --root exp/nc/g{g} --k {32,64} --out exp/nc/g{g}/dev_k{k}`
- `python scripts/nc_decode_inputs.py --root exp/nc/g{g} --dev exp/nc/g{g}/dev_k64/e123_Qwen3-1.7B.json --out exp/nc/g{g}/inputs_qwen_k64 --datasets commonsenseqa --conds o10`
- `python scripts/phaseA_eval.py --model Qwen/Qwen3-1.7B --revision 70d244cc... --inputs exp/nc/g{g}/inputs_qwen_k64 --out exp/nc/g{g}/qa_qwen_k64 --datasets commonsenseqa --conditions pipe_ncjoint_g{g}_o10`
- `python scripts/nc_realimg.py --root exp/nc/g{g} --dev exp/nc/g{g}/dev_k{k}/e123_Qwen3-1.7B.json --token exp/vocab/v2/g{g}_scratch_local_nonw_mix --out exp/nc/g{g}/realimg_k{k}`
- `python scripts/english_beam_ci.py` (10,000 resamples, seed 0; output `exp/ci/english_beam.json`)

## Dev words, 10% noise (report split, 200 sentences)

Correct word among the candidates / word accuracy after joint decoding (%):

| Grade | k | Flips | Writing | OCR | Run time |
|---|---|---|---|---|---|
| 1 | 16 | 98.4 / 97.6 | 97.4 / 96.3 | 93.0 / 90.7 | 1,074 s |
| 1 | 32 | 99.0 / 98.1 | 98.3 / 96.9 | 94.5 / 92.0 | 2,231 s |
| 1 | 64 | 99.2 / 98.4 | 98.8 / 97.5 | 95.8 / 92.7 | 4,439 s |
| 2 | 16 | 98.0 / 97.1 | 96.8 / 95.4 | 93.3 / 91.1 | 1,023 s |
| 2 | 32 | 98.6 / 97.8 | 97.6 / 96.2 | 94.8 / 92.5 | 2,066 s |
| 2 | 64 | 98.9 / 98.0 | 98.1 / 96.5 | 95.8 / 93.0 | 4,246 s |

- k=64 is best on dev in every cell, so dev selects 64. The gain over 16 is 0.8 to 0.9 points under flips, 1.1 to 1.3 under writing noise and 1.9 to 2.0 under OCR noise. That removes about a fifth to a third of the remaining word errors.
- Time doubles with each doubling of k. The run time covers all three profiles and all dev settings, so only the ratio matters.

## Test QA: CommonsenseQA, 10% OCR noise, k=64

Only this cell was run. A full test decode of one noise condition in one grade takes about 1.4 GPU-hours at k=16, so about 5.6 at k=64; all three noisy conditions, both datasets and both grades would be about 34 GPU-hours. GSM8K alone under OCR noise would be about 10. We chose the cell where the decoder was furthest behind the noise-trained LoRA (Grade 1 CommonsenseQA under OCR noise). The CommonsenseQA decode took 1.27 and 1.23 GPU-hours.

Accuracy (%) with 95% interval, 1,221 questions:

| Grade | k=16 | k=64 | k=64 minus k=16 | Noise-trained LoRA | k=64 minus LoRA |
|---|---|---|---|---|---|
| 1 | 56.4 [53.6, 59.3] | 60.5 [57.7, 63.2] | +4.1 [2.2, 6.0] | 64.8 [62.1, 67.5] | -4.3 [-7.4, -1.2] |
| 2 | 57.2 [54.5, 60.0] | 60.4 [57.7, 63.0] | +3.1 [1.4, 4.9] | 59.3 [56.5, 62.0] | +1.1 [-2.1, 4.3] |

- k=64 raises accuracy by 3 to 4 points, significant in both grades.
- In Grade 1 it halves the deficit to the LoRA (from -8.4 to -4.3) but the LoRA is still significantly ahead. In Grade 2 the two remain tied.
- GSM8K and the flip and writing conditions were not run at k=64.

## Photos (word accuracy, Qwen3-1.7B prior, `nc_joint_ocr0.1`)

| Grade | k=16 | k=32 | k=64 | k=32 minus k=16 | k=64 minus k=16 |
|---|---|---|---|---|---|
| 1 (351 images) | 37.1 | 39.2 | 37.7 | +2.1 [0.7, 3.5] | +0.6 [-1.2, 2.3] |
| 2 (44 images) | 35.0 | 35.1 | 36.3 | +0.2 [-0.8, 1.2] | +1.3 [-0.4, 3.2] |

- At the dev-selected k=64 the gain is not significant in either grade. k=32 is significantly better in Grade 1 only, but k=32 was not the dev choice, so it should not be reported as the result.
- The weights were retuned per k on simulated-noise dev words and chose a different channel mix for Grade 1 at k=64 than at k=32, which may explain the non-monotone Grade 1 numbers. Not investigated.
- Photos remain far below the 235B corrector (48.0 and 40.9); a wider list does not change that picture.

## Notes

- Slurm marks several of these jobs FAILED after the outputs are written (vLLM teardown); every output file is complete.
- One decoder configuration per k (weights from the dev tune split); no seeds to vary.

## Test QA: GSM8K, 10% OCR noise, k=64 (follow-up)

Commands as for CommonsenseQA, with `--datasets gsm8k`, decode output `exp/nc/g{g}/inputs_qwen_k64_gsm` and answers in `exp/nc/g{g}/qa_qwen_k64_gsm` (jobs 623651 to 623654). Same dev-tuned k=64 weights, prompts, extraction and 1,024-token answers as the k=16 runs. Intervals from `python scripts/english_beam_ci.py`. The decodes took 5.27 and 5.15 GPU-hours and answering 0.05, so 10.5 GPU-hours of an 11-hour budget.

Accuracy (%) with 95% interval, 1,319 questions:

| Grade | k=16 | k=64 | k=64 minus k=16 | Noise-trained LoRA | k=64 minus LoRA |
|---|---|---|---|---|---|
| 1 | 49.1 [46.5, 51.9] | 51.6 [49.0, 54.3] | +2.5 [0.7, 4.2] | 50.1 [47.4, 52.8] | +1.5 [-1.1, 4.2] |
| 2 | 50.3 [47.6, 53.0] | 53.9 [51.2, 56.6] | +3.6 [2.0, 5.2] | 48.8 [46.1, 51.5] | +5.1 [2.5, 7.7] |

- k=64 raises GSM8K accuracy under OCR noise by 2.5 and 3.6 points, significant in both grades.
- Against the noise-trained LoRA, Grade 2 turns from a tie (+1.5 [-1.1, 4.2] at k=16) into a significant lead of 5.1 points. Grade 1 moves from -1.0 to +1.5 and is still a tie.
- Decoding the 1,319 questions took about 5.2 hours on one H200 at k=64 (about 14 s per question, including the top and per-word readings the script also writes), against about 1.3 hours at k=16.

Total for this report: 16.9 GPU-hours (6.4 for the first round, 10.5 for GSM8K).
