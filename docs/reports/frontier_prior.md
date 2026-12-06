# Photos with the 235B model as our decoder's print prior (2026-12-06)

On real photos a bigger print prior does not help our decoder, and the 235B model correcting liblouis output stays ahead in Grade 1 on labels it cannot have memorized. The photo gap is therefore not about the prior's size or about memorized labels.

Setup. Qwen3-235B-A22B-Instruct-2507-FP8 (revision e156cb4e) as the LLMScorer of the revision 3 decoder, tensor parallel 4 (`brltok/nc_pipeline.py`, flag added with default 1; test `tests/test_llm_scorer.py`). Weights tuned on dev with the same `nc_dev.py` grid as the small priors (`exp/nc/g{1,2}/dev/e123_Qwen3-235B-A22B-Instruct-2507-FP8.json`), then `nc_realimg.py` on the 401 BrailleBench photos (`exp/nc/g{1,2}/realimg/e5_Qwen3-235B-A22B-Instruct-2507-FP8.json`). Joint decoding with the OCR channel at eps 0.1, as for the small priors. Paired bootstrap over images, 10k resamples, seed 0 (`scripts/frontier_prior_analysis.py`, `exp/frontier/prior_analysis.json`).

## Word accuracy (95% CI)

| Reader | G1 (351 images, 727 words) | G2 (44 images, 609 words) |
|---|---|---|
| liblouis | 21.2 [17.3, 25.2] | 22.7 [17.6, 28.0] |
| Our decoder, Qwen3-1.7B prior | 37.1 [32.4, 41.8] | 35.0 [28.7, 42.6] |
| Our decoder, Llama 3.1 8B prior | 36.7 [31.9, 41.4] | 38.4 [32.1, 45.7] |
| Our decoder, Qwen3-235B prior | 37.3 [32.5, 41.9] | 36.8 [30.4, 44.5] |
| 235B corrects liblouis | 47.9 [42.4, 52.9] | 40.4 [31.6, 48.9] |

- 235B prior minus 1.7B prior: G1 +0.1 [-0.6, +0.8], G2 +1.8 [0.0, +3.8].
- Our decoder (235B prior) minus 235B correction: G1 -10.6 [-14.7, -6.4] (significant), G2 -3.6 [-10.4, +3.8] (not significant).

## Memorization check

`scripts/frontier_memo.py`, `exp/frontier/memo/result.json`. The 235B model gets the first half of each label (labels of at least 4 words) and continues greedily. A label counts as memorized if the continuation matches the rest at 80% word accuracy or more. None of the 85 testable labels is memorized. The other 306 labels are too short to test (1 to 3 words, mostly names and word pairs).

| Labels | Images (G1 / G2) | liblouis | 235B correction | Decoder, 235B prior |
|---|---|---|---|---|
| G1 testable, not memorized | 57 | 34.5 | 70.9 | 49.8 |
| G1 too short to test | 294 | 13.1 | 33.8 | 29.6 |
| G2 testable, not memorized | 28 | 23.8 | 42.1 | 38.1 |
| G2 too short to test | 16 | 2.9 | 11.8 | 14.7 |

The corrector's Grade 1 lead is largest on the longer, non-memorized labels (+21 points), so recall of famous lines does not explain it. The famous line noted in `frontier.md` appears in BrailleBench as fragments on separate images ("with our hearts" is one), which are too short to test; the short labels are mostly names and word pairs, which a model cannot complete from memory either.

## Reading

The decoder's photo ceiling comes from its candidates, not its prior. It rescores up to 16 readings per detected word and keeps the detected word boundaries. The corrector rewrites the whole liblouis string freely, so it can repair split and merged words and readings outside the reader's candidate set. On QA under simulated noise the order reverses: our decoder beats the same corrector by 14 to 30 GSM8K points (`frontier.md`), because there word boundaries survive and numbers must be read exactly, not guessed.

## Commands

```
M="--llm Qwen/Qwen3-235B-A22B-Instruct-2507-FP8 --llm-revision e156cb4efae43fbee1a1ab073f946a1377e6b969 --llm-tp 4 --llm-mem 0.8"
sbatch -J fp-nc-g1 scripts/frontier_run.sbatch bash -c "python scripts/nc_dev.py --root exp/nc/g1 $M && python scripts/nc_realimg.py --root exp/nc/g1 --dev exp/nc/g1/dev/e123_Qwen3-235B-A22B-Instruct-2507-FP8.json --token exp/vocab/v2/g1_scratch_local_nonw_mix $M"   # G2 likewise; its nc_realimg step reran alone as fp-ri-g2
sbatch -J fp-memo scripts/frontier_run.sbatch python scripts/frontier_memo.py --model Qwen/Qwen3-235B-A22B-Instruct-2507-FP8 --revision e156cb4efae43fbee1a1ab073f946a1377e6b969 --tensor-parallel-size 4 --out exp/frontier/memo
python scripts/frontier_prior_analysis.py --out exp/frontier/prior_analysis.json   # CPU
```
Commit a4f0fec (scripts, tensor-parallel prior). GPU time: 7.7 GPU-hours (4 GPUs: G1 decoder 50 min, G2 decoder 42 min failed + 13 min rerun, memorization 11 min).
