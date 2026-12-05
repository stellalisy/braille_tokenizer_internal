# Correction baselines on liblouis output (2026-12-04)

Report for merging into NOTES.md, RESULTS.md and the paper. Question: does simply correcting the liblouis
pipeline's text, with a spell checker or with the LLM itself, get the noisy-channel decoder's gain? **No.**
Both correctors recover at most 35% of the pipeline's noise loss on CommonsenseQA and none on GSM8K,
where the revision 3 decoder recovers 58 to 90% and 40 to 67%. On real photos the LLM corrector comes close
to the decoder (35 to 36 vs 37 on G1 word accuracy), but it changes clean text and costs Llama 3.1 8B
6 points of clean CommonsenseQA.

## Setup
- **Inputs:** the liblouis pipeline files `data/v2inputs/{ds}/pipe_g{1,2}_{p0,p10,w10,o10}.jsonl`
  (clean, 10% dot flips, writing, OCR noise; seed 4343), both datasets, full test sets.
- **Spell check** (`brltok/spellfix.py`, `scripts/baseline_spellfix.py`, CPU): symspellpy 6.10.2, Damerau
  edit distance up to 2 (0 for words up to 2 letters, 1 up to 4 letters), frequency dictionary of 194,445
  words from `data/phaseB/train.jsonl` counts plus the Stage A word list with wordfreq 3.1.1 frequencies.
  Only alphabetic tokens change; numbers, punctuation and liblouis escape codes are kept; case is kept.
  Tests: `tests/test_spellfix.py`.
- **LLM correction** (`scripts/baseline_llmfix.py`, v2): each LLM corrects its own input in separate calls
  before answering. The question is sent alone ("...read from braille by an imperfect reader and may
  contain misspellings and wrong words. Rewrite the question with the errors corrected. Do not answer or
  solve it. Output only the corrected question."), and an item's answer choices are sent together as
  lettered lines. Greedy, thinking off. Prompts fixed in advance, not tuned.
- **Answering:** `scripts/phaseA_eval.py`, same prompts, extraction and scoring as every other row
  (thinking off, 8,192 tokens). Qwen3-1.7B (rev 70d244cc) and Llama 3.1 8B Instruct (main).
- **Comparison rows:** liblouis pipeline (`exp/v2llm/print_pipe`, `exp/v2llm/llama_print_pipe`,
  `exp/v2llm/llama_pipe_g2`), revision 3 joint decoding with the same LLM as print prior
  (`exp/nc/g{1,2}/qa_{qwen,llama}`), print (Qwen 68.3 / 83.0, Llama 70.8 / 84.5).

## Decisions and dead ends (2026-12-04)
- **v1 of the LLM corrector was discarded.** It corrected the question and each answer choice in separate
  calls with one generic prompt. Llama 3.1 8B answered or started solving questions ("...at a bank.",
  "To find ...") and refused to correct lone choices ("There is no text to correct"), so its
  CommonsenseQA fell to about 20% even on clean input. Results kept in `exp/baselines/qa_llmfix_*` for the
  record. v2 sends the question alone with "Do not answer or solve it", and the choices together.
- **v2 choice parsing.** Noise garbles the letter markers themselves ("E* talk", "N) exkmine"), so the
  first v2 run often failed to parse choices back and kept them uncorrected (up to 646 of 1,221 items).
  The final run also accepts exactly n reply lines in order; parse failures are now 26 to 66 of 1,221
  noisy items (kept as liblouis), 0 to 2 clean.
- **Stale results.** phaseA_eval resumes from existing chunks in its output directory, so a first eval of
  the rerun silently reused the old v2 outputs. Those directories were moved to
  `exp/baselines/stale_qa_llmfix2_*_run1` and the evals rerun into empty directories; the table uses the
  rerun.

## QA results
CommonsenseQA / GSM8K accuracy (%). Recovered = (method - liblouis) / (print - liblouis), CommonsenseQA /
GSM8K, for spell check; LLM correction; revision 3 joint.

| Model | Grade | Input | liblouis | + spell check | + LLM correction | Rev. 3 joint | Recovered: spell / LLM fix / rev. 3 |
|---|---|---|---|---|---|---|---|
| qwen | 1 | p0 | 68.1 / 81.5 | 68.3 / 81.3 | 68.4 / 80.7 | 68.0 / 79.2 |  |
| qwen | 1 | p10 | 36.0 / 21.2 | 40.6 / 22.4 | 41.3 / 19.6 | 63.5 / 59.5 | 14% / 2%; 16% / -3%; 85% / 62% |
| qwen | 1 | w10 | 38.7 / 23.5 | 43.9 / 22.5 | 42.8 / 22.3 | 62.2 / 56.2 | 17% / -2%; 14% / -2%; 79% / 55% |
| qwen | 1 | o10 | 40.2 / 26.6 | 42.8 / 25.3 | 47.3 / 27.7 | 56.4 / 49.1 | 9% / -2%; 25% / 2%; 58% / 40% |
| qwen | 2 | p0 | 68.1 / 80.7 | 68.3 / 80.8 | 68.4 / 80.4 | 68.1 / 79.8 |  |
| qwen | 2 | p10 | 36.8 / 22.9 | 37.5 / 20.0 | 43.5 / 21.0 | 62.7 / 59.7 | 2% / -5%; 21% / -3%; 82% / 61% |
| qwen | 2 | w10 | 37.4 / 23.5 | 40.8 / 22.9 | 43.2 / 24.6 | 62.8 / 55.0 | 11% / -1%; 19% / 2%; 82% / 53% |
| qwen | 2 | o10 | 42.3 / 29.0 | 41.9 / 26.0 | 46.9 / 27.3 | 57.2 / 50.3 | -2% / -5%; 18% / -3%; 58% / 40% |
| llama | 1 | p0 | 71.0 / 84.1 | 70.8 / 84.1 | 64.9 / 81.6 | 70.6 / 79.5 |  |
| llama | 1 | p10 | 40.0 / 24.4 | 43.4 / 24.9 | 50.8 / 20.3 | 67.7 / 64.4 | 11% / 1%; 35% / -7%; 90% / 67% |
| llama | 1 | w10 | 44.1 / 24.9 | 46.7 / 26.2 | 53.0 / 22.4 | 67.1 / 62.4 | 10% / 2%; 33% / -4%; 86% / 63% |
| llama | 1 | o10 | 45.0 / 30.6 | 46.9 / 30.2 | 53.6 / 28.8 | 64.0 / 56.5 | 7% / -1%; 33% / -3%; 74% / 48% |
| llama | 2 | p0 | 70.9 / 83.8 | 70.8 / 83.7 | 65.1 / 80.9 | 70.9 / 81.2 |  |
| llama | 2 | p10 | 37.4 / 26.2 | 40.9 / 25.2 | 47.8 / 22.0 | 65.9 / 64.7 | 11% / -2%; 31% / -7%; 85% / 66% |
| llama | 2 | w10 | 41.9 / 28.4 | 45.5 / 26.5 | 50.5 / 24.1 | 66.4 / 60.0 | 12% / -3%; 30% / -8%; 85% / 56% |
| llama | 2 | o10 | 44.1 / 31.5 | 46.4 / 31.8 | 52.4 / 29.9 | 60.5 / 56.1 | 9% / 1%; 31% / -3%; 62% / 46% |

- **Spell checking barely helps.** It recovers -2 to 17% of the CommonsenseQA loss and nothing on GSM8K
  (-5 to +2%). It changes 76 to 100% of noisy questions, but a word-level corrector without context often
  picks the wrong word, and it never touches numbers.
- **LLM correction helps CommonsenseQA somewhat and GSM8K not at all.** With Llama 3.1 8B it recovers 30
  to 35% of the CommonsenseQA loss (Qwen3-1.7B 14 to 25%), against 62 to 90% for the decoder. On GSM8K it
  is at or below liblouis in every condition (-8 to +2%): the corrector cannot recover garbled numbers and
  sometimes rewrites them.
- **The LLM corrector damages clean input.** Llama 3.1 8B rewrites 66 to 79% of clean questions and costs
  6 points of clean CommonsenseQA (71.0 to 64.9) and 2.5 to 3 points of clean GSM8K. Qwen3-1.7B changes
  10 to 12% of clean questions and costs 0 to 0.8.
- **So the decoder's gain does not come from "an LLM fixing typos".** Reading from the braille with the
  braille candidates, the error channel and the priors recovers 2 to 5 times more of the CommonsenseQA loss than an
  LLM rewriting liblouis's text, and all of its GSM8K gain where rewriting gets none.

## Real photos (word accuracy, scripts/realimg/realimg_score.score)
G1 351 images (727 label words), G2 44 images.

| Reader | G1 | G2 |
|---|---|---|
| liblouis | 21.2 | 22.7 |
| liblouis + spell check | 32.2 | 28.1 |
| liblouis + LLM correction, Qwen3-1.7B | 35.2 | 28.7 |
| liblouis + LLM correction, Llama 3.1 8B | 35.9 | 38.3 |
| Revision 3 joint, Qwen prior (OCR channel) | 37.1 | 35.0 |
| Revision 3 joint, Llama prior (OCR channel) | 36.7 | 38.4 |

(Revision 3 rows: joint decoding with the OCR channel at eps 0.1, `exp/nc/g{1,2}/realimg/e5_*.json`.
Photo correction used the v2 prompt with "it is a short passage, not a question to answer". v1 gave
36.7 / 31.0 for Qwen and 32.3 / 38.4 for Llama.

- **On photos the correctors get much closer.** Spell checking closes about two thirds and LLM correction
  about 90% of the gap between liblouis and the decoder on G1. Photo labels are short phrases where an LLM
  rewrite can recover a whole phrase from a few clear words. The decoder is 0.8 to 1.9 points ahead on G1
  (36.7 to 37.1 vs 35.2 to 35.9) and ties or trails on the 44 G2 images (35.0 to 38.4 vs 28.7 to 38.3). n is small (727 and about 160 words), so these photo
  differences between the decoder and the LLM corrector are within noise; bootstrap intervals will tell.

## Commands
```
python scripts/baseline_spellfix.py --out exp/baselines/inputs_spell                      # CPU
python scripts/baseline_llmfix.py --model Qwen/Qwen3-1.7B --revision 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e --out exp/baselines/inputs_llmfix2_qwen
python scripts/baseline_llmfix.py --model meta-llama/Llama-3.1-8B-Instruct --out exp/baselines/inputs_llmfix2_llama
python scripts/phaseA_eval.py --model <m> [--revision <r>] --inputs exp/baselines/inputs_{spell,llmfix2_<m>} --out exp/baselines/qa_{spell,llmfix2}_<m> --conditions pipe_{spell,llmfix2}_g{1,2}_{p0,p10,w10,o10}
python scripts/baseline_table.py > exp/baselines/table.md
```
Per-item details for bootstrap: `exp/baselines/qa_*/{ds}_<cond>_details.jsonl`. liblouis 3.32.0; data
`data/v2inputs/manifest.json`; commits c6127c9, a040232, 5d934a6 (+ this report).

GPU time: 1.0 h (16 short jobs; spell check on CPU).

## Not done
- Correction with a frontier model (part of the frontier-model track, if run).
- Bootstrap intervals (separate track; details files are in place).
