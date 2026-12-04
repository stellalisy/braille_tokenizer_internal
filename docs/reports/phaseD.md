# Phase D: braille output (outline stage 3)

Report for merging into NOTES.md, RESULTS.md and the paper (sec:res-output, tab:output). Dates are 2026-12-04.

## Result

A learned braille output head on the frozen model writes GSM8K solutions in braille that liblouis reads back correctly 47 to 57% of the time. The stock model scores 0 to 5% when asked to answer in braille. Print accuracy is identical with the head switched off. With the head on, it is 0.7 to 1.6 points lower, because the head occasionally emits braille inside a print answer.

GSM8K test (1,319 items), Qwen3-1.7B (revision 70d244cc), thinking off, greedy. Accuracy (%) after liblouis back-translation:

| Method | G1 | G2 |
|---|---|---|
| Stock model, print question, braille answer (BrailleBench EN-G, Braille ASCII) | 4.0 | 0.0 |
| Stock model, braille question, braille answer (BrailleBench G-G, Unicode) | 1.5 | 0.5 |
| Stage-3 head, print question, braille answer (EN-G) | **48.5** | **56.6** |
| Stage-3 head, braille question, braille answer (G-G, stage-1 T3 E2 input) | **47.4** | **51.4** |
| For reference: same model, print question, print answer, head off | 82.9 | 82.9 |

- **Scoring.** For the stage-3 rows, each braille run of the output is back-translated with liblouis, any print tokens are kept, and the print text is scored with BrailleBench's answer extraction and math_verify. BrailleBench's own braille-output scoring also works on the stage-3 output: it reads the boxed braille answer as Braille ASCII and back-translates only that. It gives 44.1 / 44.8 (G1, EN-G / G-G) and 54.4 / 49.3 (G2), within 2.5 points of the numbers above. The stock rows use BrailleBench's scoring.
- **Braille validity.**
  - Stage 3: 97 to 98% of visible output tokens are braille. Of the braille runs, 99.6 to 100% back-translate without an undefined-cell escape. They round-trip exactly (back, then forward) 99.2 to 99.3% of the time in G1 and 92.9 to 93.1% in G2; G2 contractions do not always come back identical.
  - Stock: the extracted answer is braille with no English and no escape in 16 to 21% of items for EN-G and 43 to 76% for G-G. The model writes English in 77 to 82% of EN-G items.
- **Where stage 3 fails.** 131 to 246 items (10 to 19%) hit the 2,048-token limit, and these are repetition loops (for example a separator line "---" repeated until the limit), not long solutions. Excluding them, G1 EN-G accuracy is 57%. The frozen model reads its own braille output through the stage-1 table, and a run of identical cells does not tell it when to stop.
- **Print accuracy (freeze).**
  - Base model parameter hash 88a03ccf... before and after training, and before and after every evaluation (`train_log.json`, `eval/config.json`).
  - Head off, same harness: 82.94 for both grades. Phase A's thinking-off print score is 82.8 with vLLM.
  - Head on, EN-EN prompt: 81.35 (G1) and 82.26 (G2). The head takes 0.4 to 0.7% of output tokens in print answers. The stage-3 model should therefore switch the head off when braille output is not asked for. Alternatively, the print-target share in training can be raised.
- **Learning curve.** The dev set (held-out training questions, never test) chose learning rate 3e-4 over 1e-3. It also chose 10,000 steps over 3,000 (G1 dev loss on the EN-G answers 0.366 to 0.350; G2 0.567 to 0.535). On test, the 3,000-step heads score G1 48.6 / 47.5 and G2 53.4 / 49.4 (EN-G / G-G), so the extra steps help G2 only.

## Method

- **Head** (`brltok/output_head.py`, 2 tests in `tests/test_output_head.py`). The output vocabulary is the print vocabulary followed by the T3 braille vocabulary (G1 1,146 units, G2 3,058). The logit of braille unit b is h · (M E[b]) + c_b:
  - E is the frozen stage-1 T3 E2 input table (`exp/phaseB/train/g{1,2}_t3_e2_s0/table.pt`);
  - M is a learned linear map initialized to the identity;
  - c is a learned bias.
  
  Qwen3-1.7B ties its print input and output embeddings, so at initialization a unit scores like the print text it expands to. Trainable parameters are 4.2M (M and c). The model, its print head and the stage-1 table are frozen, and the body runs without gradients.
- **Training** (`scripts/phased_train.py`), batch 16, half QA and half transcription. QA examples rotate over three prompts:
  - EN-G: BrailleBench prompt, print question, braille answer.
  - G-G: braille question spans read by the stage-1 table, braille answer.
  - EN-EN: print answer.
  
  Transcription examples alternate print to braille ("Print: … \nBraille:") and braille to print (stage 1's format). The braille targets are the frozen model's own print answers to the training questions (`data/phaseB/qa/train.jsonl`), forward-translated line by line with liblouis 3.32.0. Line breaks and `<|im_end|>` stay print tokens. The loss is cross-entropy over the joint vocabulary. AdamW, 100-step warmup, cosine schedule, seed 0, checkpoints every 500 steps.
- **Why print targets are in the mix.** A first debug run trained only on braille targets. With the head on, a print EN-EN answer then came out 99.7% braille. Adding the EN-EN and braille-to-print examples brought the dev print leak to 0.03 to 0.06% of print-target tokens.
- **Evaluation** (`scripts/phased_eval.py`). Batched greedy decoding over the joint vocabulary with a KV cache, 2,048 new tokens, Unicode BrailleBench prompts. Generated braille units are fed back through the stage-1 input table.
- **Baseline** (`scripts/phased_stock.py`). vLLM, the same model, BrailleBench EN-G1/EN-G2/G1-G1/G2-G2 prompts in Braille ASCII and Unicode, 8,192 new tokens, BrailleBench braille-output scoring. All eight stock conditions:

  | Condition | Accuracy (math_verify) | Wrote English | Valid braille answer | Truncated |
  |---|---|---|---|---|
  | EN-G1 ASCII | 4.02 | 79.8 | 18.4 | 259 |
  | EN-G1 Unicode | 4.78 | 76.6 | 21.3 | 15 |
  | G1-G1 ASCII | 1.14 | 6.7 | 53.3 | 38 |
  | G1-G1 Unicode | 1.52 | 23.0 | 42.6 | 986 |
  | EN-G2 ASCII | 0.00 | 82.1 | 16.5 | 95 |
  | EN-G2 Unicode | 0.00 | 79.6 | 18.9 | 12 |
  | G2-G2 ASCII | 0.30 | 11.5 | 75.9 | 320 |
  | G2-G2 Unicode | 0.53 | 19.9 | 52.6 | 892 |

## Runs and commands

- Stock: `exp/phaseD/stock/` (job 567384): `python scripts/phased_stock.py --out exp/phaseD/stock`.
- Learning-rate check (3,000 steps): `exp/phaseD/g{1,2}_lr{1e-3,3e-4}_s0/` (jobs 567430 to 567433).
- 3,000-step evaluations: `exp/phaseD/g{1,2}_lr3e-4_s0/eval/` (jobs 567502, 567504).
- Final heads, 10,000 steps: `exp/phaseD/g{1,2}_lr3e-4_10k_s0/` (jobs 567501, 567503). Command: `python scripts/phased_train.py --grade G --stage1 exp/phaseB/train/gG_t3_e2_s0 --out exp/phaseD/gG_lr3e-4_10k_s0 --lr 3e-4 --steps 10000 --eval-every 1000 --save-every 500`.
- Final evaluations: `exp/phaseD/g{1,2}_lr3e-4_10k_s0/eval/` (jobs 567669, 567670): `python scripts/phased_eval.py --run <run> --conds en_g,g_g,en_en,en_en_nohead`.
- Each `train_log.json` and `eval/config.json` records the command, git commit, liblouis version (3.32.0), base hash and Slurm job.
- Code commits: 9c865fc, 5c9c363, d7879f0.

GPU time: 6.4 h (debug 0.1 h, stock baseline 1.1 h, four learning-rate runs 0.8 h, two 10k trainings 1.2 h, four evaluations 3.3 h).

## Not done

- One seed only.
- Noisy input (dot flips) with braille output is not tested.
- No fix yet for the repetition loops. Candidates:
  - train with more examples that end in repeated-cell lines;
  - a stop rule on repeated units at decoding time, which is a patch and would need to be justified.
