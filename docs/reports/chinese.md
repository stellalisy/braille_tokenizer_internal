# Phase E: Chinese braille with dropped tones

## Setup and decisions (2026-12-04)

**Data.** The Vision-Braille sentence corpus (Wu et al., arXiv 2407.06048), Hugging Face `Violet-yo/Chinese-Braille-Dataset-10per-Tone` (revision d2545e5) and `-No-Tone` (d45f6a8), Apache-2.0. Leipzig news sentences brailled with the China Braille Online Platform tools (GF 0019-2018), then 90% (10per) or 100% (No-Tone) of tone cells removed at random by the authors. 525,072 / 65,634 / 65,634 train / validation / test sentences. The BrailleLLM release (EMNLP 2025, 49,554 / 1,000 Chinese pairs) uses an ASCII braille encoding without a documented tone protocol, so it is not used here.

`scripts/zh_build.py` (seed "zh-phaseE") writes `data/zh/`: train (10per training sentences with at most 384 cells and 192 characters), dev (1,000 validation sentences) and test (2,000 test sentences), seeded samples, each with the 10per and No-Tone braille of the same sentence. Every method below is scored on exactly these 2,000 test sentences. Dev is used for all tuning.

**Rule-based reader.** liblouis 3.32.0 ships zh-chn, zh-hk, zh-tw, zh_CHN, zhcn-cbs, zhcn-g1 and zhcn-g2. `zhcn-g1.ctb` is the table that matches this braille: its forward translation reproduced the corpus's full-tone braille for the sentence checked by hand, and 71% of 10per dev words (1,140 of 1,599) are exactly its full-tone braille with some tone cells deleted; the rest differ mostly by polyphonic characters and punctuation attached to words. Its back-translation writes one fixed character per syllable (有的地方 comes back as 友的 馰匚), so the pipeline is liblouis back-translation followed by an LLM (Qwen3-1.7B, thinking off) asked to rewrite the homophone transcription into correct Chinese.

**Our method.** The revision 3 noisy-channel reader (docs/design_noisy_channel.md), adapted at sentence level. Braille word boundaries do not match Chinese word boundaries (only 548 of 3,000 dev sentences have equal counts, mostly because punctuation cells attach to words), so word-local decoding is out. Here there is no cell noise; the ambiguity is homophones and missing tones, which needs sentence context. So:
- reader: a cell-to-character transformer (6+6 layers, d 512) over the whole braille sentence; its beam (16) gives candidate sentences;
- tone channel: log probability that the observed braille is the candidate's full-tone braille (liblouis zhcn-g1 forward) with tone cells dropped, keep probability 0.1; other edits (polyphones liblouis reads differently, punctuation) cost a fixed penalty (`brltok/zh.py: tone_logp`);
- braille prior: a 6-layer cell LM over full-tone braille, trained on liblouis forward translation of 200,000 training sentences, scoring the candidate's full-tone braille;
- print prior: Qwen3-1.7B log probability of the candidate.
Weights are chosen on dev by lowest CER (`scripts/zh_eval.py`). Joint decoding does not apply: each candidate is a whole sentence.

**Vision-Braille baselines, run on the same test sentences.** v1, `Violet-yo/mt5-small-ft-Chinese-Braille` (trained on the 10per training split; beam 5 as in its card; reported 62.3 test BLEU on the full test split). v2, `Violet-yo/Vision-Braille-Qwen3-8B` (revision c306aca; the checkpoint behind the paper's 83.28 BLEU on an unreleased passage-level test set at 10% tones; its exact prompt; braille without word spaces as in its training data; greedy instead of the paper's sampling at temperature 0.95). v2 was trained on their full-tone sentence and passage corpora from the same Leipzig source; overlap with these test sentences is not ruled out.

**Metrics.** CER and corpus BLEU-4 over characters (every CJK character a token, as sacrebleu's "zh" tokenizer), after removing whitespace and mapping half-width punctuation to full width for every hypothesis and reference (`brltok/zh.py`).

## Results (2026-12-04)

The noisy-channel reader translates tone-dropped Chinese braille with a 2.9% character error rate, against 25.6% for Vision-Braille's released mT5 and 33.6% for its released Qwen3-8B on the same 2,000 test sentences. Rule-based back-translation does not work at all on this braille.

Test set, 2,000 sentences; CER (%, lower is better) / BLEU-4 (higher is better):

| Method | 10% of tones kept | No tones |
|---|---|---|
| liblouis zhcn-g1 back-translation | 227.8 / 0.8 | 241.8 / 0.3 |
| liblouis, then Qwen3-1.7B rewrite | 232.2 / 0.9 | 247.0 / 0.5 |
| liblouis on full-tone braille (reference: every tone present) | 68.3 / 7.9 | |
| liblouis on full-tone braille, then Qwen3-1.7B rewrite (reference) | 68.4 / 7.7 | |
| Vision-Braille v1, mT5-small (released) | 25.6 / 59.8 | 25.9 / 59.3 |
| Vision-Braille v2, Qwen3-8B (released), greedy | 33.6 / 68.1 | 30.9 / 70.9 |
| Vision-Braille v2, Qwen3-8B, the paper's sampling | 34.7 / 68.9 | 34.9 / 70.2 |
| Ours: reader top reading | 4.4 / 91.7 | 4.5 / 91.5 |
| Ours: reader + tone channel | 4.3 / 91.8 | 4.5 / 91.6 |
| Ours: reader + braille prior | 5.9 / 90.3 | 5.9 / 90.2 |
| Ours: reader + print prior (Qwen3-1.7B) | 4.5 / 93.1 | 4.5 / 93.1 |
| Ours: reader + tone channel + print prior | 2.9 / 94.7 | 2.9 / 94.6 |
| **Ours: reader + tone channel + braille prior + print prior** | **2.9 / 94.8** | **2.9 / 94.6** |
| Ours, best candidate in the beam (ceiling) | 2.1 / 96.2 | 2.2 / 96.1 |

- **The noisy-channel reader cuts character errors by 89% relative to the best released Vision-Braille model** (2.9 vs 25.6 CER, mT5) and by 91% relative to their Qwen3-8B. Their v1 paper reports 62.3 BLEU on the full test split; the released mT5 gives 59.8 on our sample, so the sample is comparable.
- **The tone channel and the print prior only help together.** Each alone barely moves the reader (4.4 to 4.3 and 4.5 CER), but together they cut errors by a third (4.4 to 2.9) and close two thirds of the gap to the beam's ceiling (2.1). Alone, the LLM prefers fluent homophones that the braille rules out; the channel keeps candidates consistent with the cells, and the LLM then chooses among consistent readings.
- **The braille prior does not help in Chinese.** Alone it hurts (5.9 CER at the smallest weight tried) and in the full model it adds 0.07 points. Here the braille has no cell noise: every candidate shares the same tone-less cells, so a prior over braille can only judge tones, which carry little information next to an LLM over characters.
- **Dropping the remaining 10% of tones costs almost nothing** (2.9 / 94.8 vs 2.9 / 94.6). The reader and the LLM recover tones from context.
- **Rule-based back-translation fails on this braille.** liblouis zhcn-g1 cannot parse syllables whose tone cell is missing and emits cell escapes (`\156/`), so its CER exceeds 100% and no LLM rewrite can repair it. Even with every tone present it reaches only 68% CER, because it writes one fixed character per syllable and the LLM rewrite does not recover the right homophones from that. The outline's prediction holds: Chinese braille with dropped tones is where the pipeline is weak and a learned front end wins.
- **Train/test overlap is negligible:** 4 of the 2,000 test sentences (and 1 of 1,000 dev) also occur in our training data.

Caveats:
- One seed, one 2,000-sentence test sample. The Vision-Braille v2 model was trained on their own full-tone sentence and passage corpora from the same Leipzig source; overlap with our test sentences is not ruled out, and would favour it.
- Vision-Braille v2's headline 83.28 BLEU is on a passage-level test set at 10% tones that is not released, so it is not comparable with these sentence-level numbers. Some of its outputs on our sentences drop or repeat parts of the sentence; we did not analyse these further.
- Our weights were picked on 1,000 dev sentences from a small grid (`scripts/zh_eval.py`): s 1, tone channel 1, braille prior 0.1, LLM 1 for the full model.

**Models.** Reader: 6+6-layer cell-to-character transformer, d 512, vocabulary of the characters seen at least twice in training, 50,000 steps of 96 sentences, seed 0, greedy dev CER 5.2% (`exp/zh/reader`, 1.2 h). Braille prior: 6-layer cell LM, 2.25 bits per cell on dev full-tone braille (`exp/zh/cell_lm`, 0.1 h).

**Runs.** `exp/zh/features/` (candidates and scores), `exp/zh/eval_Qwen3-1.7B.json` (tuning and test), `exp/zh/baselines/` (every baseline, per sentence), `exp/zh/test_*_reader+channel+braille+llm.jsonl` (our outputs). Commands, git commits and liblouis 3.32.0 are in each result file; data in `data/zh/manifest.json`.

Commands:
```
python scripts/zh_build.py
python scripts/zh_train.py --task reader --out exp/zh/reader
python scripts/zh_train.py --task cell_lm --out exp/zh/cell_lm --steps 20000 --batch 64 --lr 3e-4 --eval-every 2000
python scripts/zh_features.py --split dev; python scripts/zh_features.py --split test
python scripts/zh_eval.py
python scripts/zh_baselines.py --method {liblouis,liblouis+llm,vb_mt5,vb_qwen8b} --split test [--sample] [--full-tone --conds 10per]
```

**GPU time:** 2.2 h (reader 1.2, braille prior 0.1, candidate scoring 0.7, baselines 0.2). An earlier Vision-Braille v2 run with the thinking-off template produced only "。" for 923 of 2,000 sentences and is superseded by the runs above.
