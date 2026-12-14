# Paper number audit (2026-12-14)

Audited source: `/gpfs/scrubbed/stelli/braille/overleaf/paper/acl_latex.tex` at commit 054c8f3 (line numbers below are for that commit). The working copy has since moved to 59a7200; the table-cell errors in item 12 are still present there. Nothing in the paper, RESULTS.md or NOTES.md was edited. No GPU was used.

**Summary.**

- Items 1 to 3 are the same model, prompts and inputs answered in different runs. vLLM greedy decoding is not bit-identical across runs, so long GSM8K answers diverge (180 to 450 of 1,319 responses differ) and accuracy moves by up to 0.7 points. Every value is right for its run.
- Items 4, 5, 6, 7 have one answer each: 5,080; Llama 3.1 8B; the spread is a standard deviation; the two photo numbers are two runs of the same corrector.
- **Eleven table cells and four text numbers are off by 0.1 (or one percent) from double rounding.** They came from my report tables, which rounded to two decimals and then to one. Exact values are below.
- Three text claims disagree with stored results by more than rounding: the decoder's lead over the correction baselines is up to 44 points, not 40; the 64-candidate GSM8K gains quoted are the 1,024-token values; the three-seed GSM8K recovery range tops at 62%, not 61%.
- One statement in my own earlier report was wrong (item 3, last row).

All accuracies below are recomputed from per-item detail files as correct / n (three-seed systems: pooled over seeds), rounded half-up once. Helper scripts (not committed): `/gpfs/scrubbed/stelli/braille/tmp_audit/audit_{tables,text,base,th}.py`, `a7.py`.

## Items 1 to 11

| Item | Ground truth | Source | What the paper should say |
|---|---|---|---|
| 1. Stock Qwen3-1.7B, print GSM8K | Four runs. **82.79** Phase A run (job 504794, commit 0214f23; the 1,024-token run 504533 also gives 82.79). **83.02** pipeline run (job 514538, commit 6021ec3). **82.41** Phase C base run (job 569522, commit 397f98a). **82.94** output-head harness with the head off (Phase D eval, `en_en_nohead`, 0 truncated). The first three use `scripts/phaseA_eval.py` with identical prompts (0 of 1,319 differ), the same input file hash, model revision, vLLM 0.34.0, greedy, 8,192 tokens; 180 to 256 responses and 14 to 15 item scores differ between them. Not a prompt, token-limit or item-set difference. | `exp/phaseA/qwen3-1.7b-8k`, `exp/v2llm/print_pipe`, `exp/phaseC/base_print` (`gsm8k_print_details.jsonl`, `config.json`); `exp/phaseD/g{1,2}_lr3e-4_10k_s0/eval/result.json` | Keep each value where it is: 82.8 in tab:phaseA, line 144, line 157, tab:grid and its text (Phase A run); 83.0 in the tab:nc caption and both reading-versus-answering paragraphs (pipeline run, the one paired with decoder and gated answers); 82.4 in tab:ablations and at "The stock model run through the same evaluation scores 82.4", line 655 (Phase C run); 82.9 at "With the head off, print accuracy is unchanged (82.9)" (Phase D harness). The Statistics sentence "GSM8K 82.4 to 83.0" is correct. |
| 1. Print CommonsenseQA | **68.30** (834 of 1,221) in all three phaseA_eval runs; 5 responses differ between runs, no score differs. Phase A stored exact match (47.75) as primary; choice scoring of the same answers is in `csqa_choice.json`. | same directories; `exp/phaseA/qwen3-1.7b-8k/csqa_choice.json` | 68.3 everywhere. Correct as printed. |
| 2. Clean pipeline GSM8K | **81.80 / 81.43** (G1 / G2) in the Phase A run (job 504794). **81.50 / 80.74** in the pipeline run (job 514538). Same prompts and input files (0 prompts differ); 251 and 255 responses differ, 30 and 44 extracted answers differ. Run-to-run variation, as in item 1. | `exp/phaseA/qwen3-1.7b-8k/gsm8k_pipe_g{1,2}_p0_details.jsonl`; `exp/v2llm/print_pipe/` same names | Both are right. tab:phaseA, tab:phaseA-noise and line 157 keep 81.8 / 81.4 (with print 82.8, same run). Gate paragraph, tab:curve, tab:ablation, tab:nc keep 81.5 / 80.7 (the run that is paired per item with the decoder). If one set is wanted everywhere, use the pipeline-run values in item 3, row 2, with print 83.0. |
| 3. Pipeline under flips, GSM8K | Phase A run: G1 **81.80 / 61.87 / 41.77 / 21.30**, G2 **81.43 / 63.61 / 40.33 / 22.59** (0 / 2 / 5 / 10%). Later runs: G1 **81.50 / 61.41 / 41.62 / 21.23**, G2 **80.74 / 63.68 / 40.11 / 22.90** (0 and 10% from job 514538; 2 and 5% from job 628656, commit 2ee9376). Prompts identical; 318 to 454 responses differ per cell. | `exp/phaseA/qwen3-1.7b-8k/`; `exp/v2llm/print_pipe/`; `exp/nc/curve/pipe_8k/` | tab:phaseA-noise as printed (61.9 / 41.8 / 21.3; 63.6 / 40.3 / 22.6). tab:nc, tab:ablation, tab:curve as printed (21.2 / 22.9; 61.4 / 41.6; 63.7 / 40.1). Different runs, both right. |
| 3. Pipeline under flips, CommonsenseQA | Phase A run, choice-scored: G1 **68.06 / 59.54 / 47.75 / 36.04**, G2 **68.06 / 59.13 / 46.68 / 36.77**. Later runs: identical except G1 at 5%, **47.67** (0 to 7 responses differ per cell). | `exp/phaseA/qwen3-1.7b-8k/csqa_choice.json`; later runs as above | tab:phaseA-noise 47.8 and tab:curve 47.7 (G1, 5%) are both right for their runs. All other CommonsenseQA pipeline cells agree. |
| 3. Correction to my earlier report | I wrote that the Phase A flip answers at 2% and 5% "come from older answering code that scores clean CommonsenseQA at 47.4 where the current pipeline run has 68.1". That is wrong. The answering code and prompts are the same; 47.4 is exact-match scoring, and the choice-scored value of those same answers is 68.06. The Phase A answers were usable. My re-answering (job 628656) is a valid extra run, which is why tab:curve and tab:phaseA-noise differ at 2% and 5%. | `docs/reports/decoder_ablation.md`, section "Noise-rate curve", bullet "Pipeline" | No paper text depends on the wrong sentence. I have not edited my report; say if I should. |
| 4. "5,078 questions" | The render check counts **5,080** question-grade pairs: GSM8K 1,319 and CommonsenseQA 1,221, each in Grade 1 and Grade 2, all with `render_match` 1.0. That is 2,540 distinct questions. It compares the question text only, not the answer choices. Nothing stored gives 5,078. | `exp/phaseA/render_check/result.json`; `scripts/check_braillebench_render.py` | Line 136: "Our liblouis build reproduces the released braille of all 2,540 questions in both grades" (or "all 5,080 renderings"). |
| 5. Print prior in the 235B paragraph | **Llama 3.1 8B.** The 235B answering run has two decoder inputs: `pipe_ncjointl` (links to `exp/nc/g*/inputs_llama`) and `pipe_ncjointq` (links to `inputs_qwen`, the 1.7B prior). The printed ranges match the Llama-prior inputs: recovery 55.1 to 86.9% CommonsenseQA and 33.0 to 56.4% GSM8K; lead over the 235B corrector 3.2 to 18.7 and 14.3 to 30.4. With the 1.7B prior they would be 40.4 to 86.9%, 29.6 to 54.1%, 0.5 to 18.7 and 11.8 to 29.2. | `exp/frontier/answer/result.json`, `exp/frontier/answer_llmfix2/result.json`, `exp/frontier/inputs_answer/` | "made with Llama 3.1 8B as print prior". The numbers in the paragraph are correct (print 96.36; pipeline 44.0 to 51.0; direct reading 75.1 and 78.6, 47.9 and 63.2, 18.3 to 38.7). |
| 6. Reader seed spread | Sample standard deviation over three reader seeds, 8,192-token answers. **Noisy cells only (12): at most 1.19** (GSM8K G1 flips: 59.51, 60.05, 57.77; range 2.28). **Clean plus noisy (16): at most 1.26** (GSM8K G1 clean: 79.23, 77.94, 76.72; range 2.51). So 1.2 and 1.3 are both right, for different cell sets, and both are standard deviations. The largest range is 2.3 (noisy) and 2.5 (with clean). | `exp/nc/seeds/ci_all_8k.json` (`decoder_seeds`) | Lines 189, 390, 402: "its accuracy has a standard deviation of at most 1.2 points across seeds" (noisy). Line 321: "spread (standard deviation at most 1.3 points)" (clean and noisy). "Varies by at most 1.2 points" reads as a range and is then false. |
| 7. Photographs, 235B correcting liblouis | Two runs of the same corrector and prompt. **Run A** (2026-12-05): 47.87 (G1), 40.39 (G2); decoder with 235B prior minus corrector **-10.59 [-14.69, -6.36]** (G1), -3.61 [-10.43, 3.82] (G2). **Run B** (job 621924, commit b570ff9): 48.01, 40.89; recomputed from its stored rows, decoder with 235B prior minus corrector **-10.73 [-14.95, -6.41]** (G1), **-4.11 [-10.79, 3.44]** (G2, not significant). Decoder scores are the same in both (37.28, 36.78). Gains of correcting the decoder's reading over correcting liblouis, run B: 3.99 / 6.33 / 4.26 (G1) and 11.17 / 11.17 / 8.37 (G2), as printed. | `exp/frontier/prior_analysis.json` (run A); `exp/frontier/fix_decoder/result.json` (run B, `rows`) | Use run B throughout, since the paired gains can only come from it: "reaches 48.0% in Grade 1 and 40.9% in Grade 2 ... (37.3 and 36.8%; Grade 1 difference -10.7 [-15.0, -6.4], Grade 2 not significant)", and drop the second mention "(48.0 and 40.9%)" as a separate number. |
| 8. Pipeline gap closed, (pipeline - ASCII) / (print - ASCII) | Unrounded: Qwen thinking off GSM8K 98.75 / 98.33, CommonsenseQA 96.34 / 99.49. Qwen thinking on GSM8K 99.81 / 98.88, CommonsenseQA **95.74** / 99.84. Llama GSM8K 100.48 / 99.90, CommonsenseQA 101.29 / 100.00. From the rounded cells of tab:phaseA the same cells give 98.7 / 98.3, 96.9 / 99.6, 99.8 / 98.9, **94.7** / 99.8, 100.4 / 99.9, 101.4 / 100.0. **True minimum: GSM8K 98.3% (Qwen thinking off, G2). CommonsenseQA 95.7% (Qwen thinking on, G1); 94.7% if computed from the table.** | `exp/phaseA/{qwen3-1.7b-8k,qwen3-1.7b-thinking-32k,llama3.1-8b-instruct-8k}/` `result.json` and `csqa_choice.json` | "at least 98% of the GSM8K gap" is right. For CommonsenseQA the unrounded minimum rounds to 96%, but a reader with the table gets 94.7%. "At least 94%" is safe under both; "at least 95%" is the true unrounded floor. |
| 9. Recovery shares at 10% noise | Definition that reproduces the paper: (decoder - pipeline) / (print - pipeline), with pipeline at the same noise and print from the same answering run (Qwen 83.02 / 68.30, Llama 84.53 / 70.84, thinking 90.30 / 74.61). **Qwen, seed 0: CommonsenseQA 57.55 to 85.28, GSM8K 38.99 to 61.96. Llama: 61.77 to 90.69 and 46.08 to 66.58. Three reader seeds: 57.44 to 85.11 and 39.04 to 61.62. Thinking on: 59.86 to 89.50 and 38.45 to 63.47.** Minimum is always G2 OCR (thinking CommonsenseQA: G1 OCR). With the clean pipeline as reference the Qwen seed-0 ranges are 58.1 to 85.9 and 40.7 to 64.0. The reviewer's 57.3 comes from rounded cells (57.2, 42.3, 68.3). | `exp/nc/g{1,2}/qa_qwen_8k`, `qa_llama_8k`, `qa_qwen_thinking`; `exp/nc/seeds/s{1,2}`; `exp/v2llm/{print_pipe,llama_print_pipe_8k,llama_pipe_g2_8k,thinking}`; `exp/phaseA/qwen3-1.7b-thinking-32k/print_pipe` | "58% to 85%" and "39% to 62%": right. "62% to 91%" and "46% to 67%": right. "60% to 90%" and "38% to 63%": right. **Three seeds: "57% to 85% and 39% to 62%"**, not 61 (lines 189 and 390). Abstract "58% to 91%" and "39% to 67%": right. The 58 is 57.55 rounded, so it cannot be reproduced from the table; "57% to 85%" is the value a reader will compute. |
| 10. Decoder then LoRA minus decoder then stock | Exact minimum **2.856** (GSM8K G2 writing 2%), maximum **11.739** (CommonsenseQA G1 OCR 10%). | `exp/nc/ablation/read_vs_answer.json`; per-item files under `exp/phaseC/*/eval_dec*` | "2.9 to 11.7 points" is right. The reviewer's 2.8 and 11.8 come from rounded cells. |
| 11a. 63.5 against 63.6 | Qwen decoder, G1 flips, CommonsenseQA: 776 of 1,221 = **63.554**, so **63.6**. Same run in all places. | `exp/nc/g1/qa_qwen_8k/commonsenseqa_pipe_ncjoint_g1_p10_details.jsonl` | tab:nc 63.6 is right. Change 63.5 to 63.6 in tab:ablation (G1 flips, CommonsenseQA, Full) and tab:rva (CSQA, 1, flips, 10%, stock model from decoder's print). |
| 11b. 37.4 against 37.3 | Pipeline, G2 writing 10%, CommonsenseQA: 456 of 1,221 = **37.346**, so **37.3**. Same run. | `exp/v2llm/print_pipe/commonsenseqa_pipe_g2_w10_details.jsonl` | tab:nc 37.3 is right. Change 37.4 to 37.3 in tab:ablation (G2 writing, CommonsenseQA, Rules). |
| 11c. 51.1 against 51.0 | LoRA, G1 flips 10%, GSM8K, three seeds pooled: **51.049** (seeds 50.49, 52.08, 50.57), so **51.0**. Same runs. | `exp/phaseC/g1_plainnz_lora_s{0,1,2}/eval/gsm8k_g1_ascii_p10_details.jsonl` | tab:rva 51.0 is right. Line 402: "59.1 against 51.0". (51.1 in tab:rva is a different cell, G1 writing: 51.150 by exact count, printed correctly.) |

## Item 12: other disagreements

### Table cells wrong by 0.1 (double rounding)

Checked every cell of tab:ablation (60), tab:curve (120), tab:rva (160) and the pipeline and noisy-channel cells of tab:nc (48) against exact per-item values. tab:nc has no error. The word-reader column of tab:nc and the Phase A, toy, grid and Chinese tables were not recomputed cell by cell.

| Table | Cell | Printed | Correct | Exact |
|---|---|---|---|---|
| tab:ablation | G1 flips, CommonsenseQA, Full | 63.5 | 63.6 | 63.554 |
| tab:ablation | G2 writing, CommonsenseQA, Rules | 37.4 | 37.3 | 37.346 |
| tab:curve | CSQA, 1, OCR, 5%, Gated | 62.6 | 62.7 | 62.654 |
| tab:curve | CSQA, 2, OCR, 5%, Decoder | 65.0 | 64.9 | 64.947 |
| tab:rva | GSM8K, 1, clean, Reading gain | +0.3 | +0.4 | 0.354 |
| tab:rva | CSQA, 1, clean, decoder's print (fine-tuned) | 74.8 | 74.7 | 74.747 |
| tab:rva | CSQA, 1, flips, 5%, Reading gain | +3.9 | +3.8 | 3.849 |
| tab:rva | CSQA, 1, flips, 10%, decoder's print (stock) | 63.5 | 63.6 | 63.554 |
| tab:rva | CSQA, 1, OCR, 10%, braille | 65.0 | 64.9 | 64.947 |
| tab:rva | CSQA, 2, writing, 5%, decoder's print (fine-tuned) | 74.5 | 74.4 | 74.447 |
| tab:rva | CSQA, 2, OCR, 5%, decoder's print (stock) | 65.0 | 64.9 | 64.947 |

The same double rounding is in the tables of `docs/reports/decoder_ablation.md`; the JSON files under `exp/nc/ablation/` hold two-decimal values and are not affected beyond that.

### Text numbers

| Where (054c8f3) | Printed | Ground truth | Source | Should say |
|---|---|---|---|---|
| Line 394 (also the main-text gate paragraph, line 130, if it repeats the range), gate, Grade 2 at 2%: "it sends 13% to 34%" | 34 | Largest share is 407 of 1,215 = 33.498%; smallest is 131 of 1,048 = 12.5% exactly. | `exp/nc/ablation/curve.json` | "13% to 33%" (tab:curve prints 33.5, which is right to one decimal). |
| Line 402: "At 5% it leads in 4, by 4.3 to 8.3 points" | 8.3 | Fine-tuned minus gated at 5%: 4.321 to 8.354 (CommonsenseQA G1 OCR). | recomputed from per-item files; `exp/nc/ablation/curve.json` has -8.35 | "4.3 to 8.4". |
| Line 402: "59.1 against 51.1" | 51.1 | 51.049 (item 11c). | as item 11c | "59.1 against 51.0". |
| Lines 189, 390: three-seed GSM8K recovery "39% to 61%" | 61 | 39.04 to 61.62 (item 9). | as item 9 | "39% to 62%". |
| Line 402: "64 candidates add 2.5 and 3.6 points on GSM8K" | 2.5, 3.6 | Those are the 1,024-token answers (51.63 - 49.13, 53.90 - 50.34). At 8,192 tokens, which the rest of the sentence uses (53.8 against 48.5; +5.2 [3.0, 7.5]; 51.6 against 50.8), the gains are **+2.1 [0.3, 3.9] and +3.7 [2.0, 5.4]**. CommonsenseQA 4.1 and 3.1 are the same at both limits. | `exp/nc/g{1,2}/qa_qwen_k64_gsm_8k`, `qa_qwen_8k`; 1,024-token: `qa_qwen_k64_gsm`, `qa_qwen` | "add 2.1 and 3.7 points on GSM8K". "All intervals exclude zero" stays true. |
| Lines 191, 390: "the decoder leads both by 8 to 40 points in every noisy cell" | 40 | Against spell check 13.6 to 39.7. Against the second correction prompt 8.2 to **44.3** (Llama, G1 flips, GSM8K: decoder 64.4, corrected text 20.1). With Qwen alone the range is 9.2 to 39.7. | `exp/baselines/qa_{spell,llmfix2}_{qwen,llama}_8k`; `exp/nc/g{1,2}/qa_{qwen,llama}_8k` | "by 8 to 44 points". |
| Lines 191, 390, abstract: correction wins back "at most 18% and 35%" of the CommonsenseQA loss and "at most 2%" of GSM8K | | Spell check: at most 17.5% and 2.1%. Second correction prompt: at most 35.1% and 2.2%. True for those two. The first correction prompt recovers up to 4.3% (Qwen) and 9.3% (Llama) of the GSM8K loss. | same | Correct if "LLM correction" means the second prompt, which is the one the 35% comes from. |
| Lines 157 and 383: "about a quarter of its accuracy at 2% flips ... in both grades and both models" | | Share of clean pipeline GSM8K accuracy lost at 2% flips: Qwen 24.4% and 21.9% (Phase A run), Llama 23.2% and **18.3%** (G2). At 5%: 48.9, 50.5, 44.4, 45.1. At 10%: 74.0, 72.3, 72.7, 69.4. | `exp/phaseA/{qwen3-1.7b-8k,llama3.1-8b-instruct-8k}/result.json` | Holds loosely; "about a fifth to a quarter" covers Llama Grade 2. |
| Line 396: channel alone "0 to 4.9 points lower" | | Reader plus channel minus reader over the 12 noisy cells: -4.91 to +0.08 (one CommonsenseQA cell is 0.08 higher). | `exp/nc/g{1,2}/qa_abl_8k`, `qa_qwen_8k` | Fine as printed. |

### Checked and correct

| Claim | Ground truth | Source |
|---|---|---|
| Abstract: Chinese 2.6%, 25.6%, 4.4% | Reader, 64 candidates, 1.7B prior, three seeds: 2.57. Vision-Braille v1: 25.6. LoRA 1.7B, three seeds: 4.35. | `exp/zh/seeds/ci_k64_1.7b.json`; tab:chinese |
| Abstract: "75% more words than back-translation" | 37.14 against 21.18 word accuracy, G1, 351 images: 1.753 times. | `exp/frontier/fix_decoder/result.json` |
| Abstract: "a quarter at 2%", "three quarters at 10%" | Pipeline-run values: loss 24.6% and 21.1% at 2% flips, 74.0% and 71.6% at 10%. | `exp/v2llm/print_pipe`, `exp/nc/curve/pipe_8k` |
| Abstract: 235B "still loses about half" | 43.97 to 50.95 against 96.36: loses 47% to 54%. | `exp/frontier/answer/result.json` |
| Abstract: "58% to 91%", "39% to 67%" | 57.55 to 90.69, 38.99 to 66.58 (item 9). | as item 9 |
| tab:rva-counts, same answerer: 1/3/0, 7/5/0, 12/0/0, 12/0/0 | Reproduced. | `exp/nc/ablation/read_vs_answer.json` |
| tab:rva-counts, whole systems: 0/5/7 at 2%, 2/6/4 at 5% (gated, one reader seed), 6/5/1 at 10% (three reader seeds) | Reproduced from per-item files. At 10%: ahead in GSM8K flips and writing both grades and CommonsenseQA G2 flips and writing; behind in CommonsenseQA G1 OCR. | recomputed; `exp/nc/ablation/curve.json`, `exp/nc/seeds/ci_all_8k.json` |
| Line 402: 5.0 to 12.7; -1.7 [-3.9, 0.6]; +1.5 [-0.5, 3.6]; +5.5 [2.7, 8.2]; +4.6 [1.9, 7.4]; 8.0 [5.4, 10.7]; 3.4 to 7.4; +4.1 [1.8, 6.4]; +3.4 [1.2, 5.7]; LoRA seed standard deviation at most 1.7 | 4.979 to 12.661; -1.668 [-3.892, 0.556]; +1.542 [-0.455, 3.614]; +5.487 [2.703, 8.245]; +4.641 [1.884, 7.371]; 8.026 [5.378, 10.674]; 3.386 to 7.426; +4.094 [1.820, 6.444]; +3.437 [1.162, 5.737]; 1.71. | recomputed from per-item files |
| Lines 392, 394, 396: 17 to 20; 4.8 to 14.1; 8.7 to 28.3; 81.4 against 81.5; 80.9 against 80.7; 2.3; 0.5; 1.1%; 7.3%; 0.8; 4% to 21%; 0.9; 2.2; 0.7 to 1.9; 34.0 to 47.8; 51% to 80%; 38% to 54%; 7 to 35; +5.5 [3.0, 8.0]; +7.5 [5.1, 10.0]; +4.5 [2.0, 6.9]; -0.7 to +0.6 | 16.98 to 20.09; 4.750 to 14.102; 8.681 to 28.279; 81.425 against 81.501; 80.895 against 80.743; 2.274; 0.491; 1.065; 7.306; 0.834; 4.46 to 21.43; 0.901; 2.199; 0.737 to 1.895; 33.965 to 47.763; 51.42 to 79.92; 37.82 to 54.38; 7.043 to 35.330; +5.509 [3.033, 7.986]; +7.531 [5.080, 10.008]; +4.448 [2.022, 6.900]; -0.737 to +0.607. | recomputed from per-item files |
| Reading versus answering: 89.0, 86.5, 75.0, 75.8 against 83.0 and 68.3; 32 of 40; 1.7 to 16.5 | 89.032, 86.480, 75.020, 75.839; 83.017, 68.305; 32; 1.720 to 16.528. | recomputed; `exp/nc/ablation/read_vs_answer.json` |
| Thinking print 90.3; tab:phaseA and tab:noise-app pipeline cells | 90.30; cells match `result.json` and `csqa_choice.json` to one decimal. | `exp/phaseA/qwen3-1.7b-thinking-32k`, `exp/phaseA/llama3.1-8b-instruct-8k` |

## Noise-trained LoRA training configuration

Confirmed for all six models. Each `train_log.json` records `python scripts/phasec_train.py --mode plain --grade {1,2} --seed {0,1,2} --train-noise 0.15 --brf-lower`, 3,000 steps, LoRA on all 28 layers. With `--train-noise 0.15` each training example draws one profile uniformly from flips, writing and OCR and one rate from U[0, 0.15] (`brltok.noise.mixed_noiser`: `rng.choice(profiles)`, `rng.uniform(0, p_max)`).

| Model | Job | Commit |
|---|---|---|
| g1 seed 0 | 613081 | e214ae4 |
| g1 seed 1 | 624319 | 7067631 |
| g1 seed 2 | 624325 | 7067631 |
| g2 seed 0 | 613091 | e214ae4 |
| g2 seed 1 | 624322 | 7067631 |
| g2 seed 2 | 624328 | 7067631 |

Source: `exp/phaseC/g{1,2}_plainnz_lora_s{0,1,2}/train_log.json`; `scripts/phasec_train.py`; `brltok/noise.py`.

## Not determined

- The word-reader column of tab:nc and the tables for Phase B, the toy task, the grid and Chinese were not recomputed from per-item files. Only the Chinese headline numbers were checked against their stored JSON.
- Why Grade 2 LoRA seed 1 scores 81.9 on print GSM8K against 89.4 and 88.2 was not investigated.
