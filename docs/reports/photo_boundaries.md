# Photos: word boundaries explain less than half of the gap to the 235B corrector (2026-12-10)

Repairing word boundaries cannot close the photo gap. Even with oracle boundaries taken from the label, the decoder gains 4.4 points in Grade 1 (37.1 to 41.5) and stays 6.3 points below the 235B model correcting liblouis (47.9). The larger part of the gap is readings the decoder never proposes. The boundary feature was therefore not built.

Setup. Photos, grade assignment, weights and channel as `scripts/nc_realimg.py` (Qwen3-1.7B print prior, joint decoding, OCR channel at eps 0.1). "Oracle boundaries" re-segments the detected cells at the word boundaries of the liblouis forward translation of the label (`brltok/boundaries.py`, Levenshtein alignment of the cell strings). It uses the label, so it is an upper bound on any boundary repair. "Ceiling" is an oracle that picks, per word, a candidate equal to a label word when one exists among the up to 16 readings. Word accuracy as `realimg_score.score`; 95% percentile bootstrap over images, 10k resamples, seed 0. Results: `exp/nc/g{1,2}/realimg/boundary_diag.json`.

## How often boundaries are wrong

| | G1 (351 images) | G2 (44 images) |
|---|---|---|
| Images with the reference word count | 65.5% | 43.2% |
| Images with every word's boundaries intact | 61.8% | 22.7% |
| Reference words with intact boundaries | 70.6% | 52.5% |
| Detected / reference words | 861 / 728 | 541 / 611 |

The recognizer splits words in Grade 1 photos (18% too many words) and merges them in Grade 2 (11% too few).

## Word accuracy

| Reader | G1 (727 words) | G2 (609 words) |
|---|---|---|
| liblouis | 21.2 | 22.7 |
| Decoder, detected boundaries | 37.1 [32.4, 41.8] | 35.0 [28.7, 42.6] |
| Decoder, oracle boundaries | 41.5 [36.9, 45.9] | 39.6 [32.1, 47.3] |
| Candidate ceiling, detected boundaries | 45.5 [40.5, 50.4] | 46.8 [39.1, 56.3] |
| Candidate ceiling, oracle boundaries | 50.3 [45.5, 54.9] | 52.1 [44.4, 60.9] |
| 235B corrects liblouis | 47.9 [42.4, 52.9] | 40.4 [31.6, 48.9] |

Paired differences:
- Oracle boundaries minus detected boundaries: G1 +4.4 [+1.9, +7.1], G2 +4.6 [+1.5, +7.8].
- Decoder with oracle boundaries minus 235B corrector: G1 -6.3 [-10.3, -2.2], G2 -0.8 [-5.3, +3.8].
- Decoder with detected boundaries minus 235B corrector: G1 -10.7 [-14.9, -6.5], G2 -5.4 [-11.0, +0.7].

## Reading

- **Boundaries account for at most 41% of the Grade 1 gap** (4.4 of 10.7 points), and that is with label-derived boundaries no real method would reach.
- **The corrector beats the decoder where boundaries are fine.** On the 230 Grade 1 images with the right word count it reads 56.5% against 49.4% for the decoder; oracle boundaries change nothing there (49.6).
- **The corrector reads words the decoder never proposes.** Its 47.9 in Grade 1 is above the candidate ceiling with detected boundaries (45.5): a perfect choice among the decoder's 16 readings per word would still lose. On the 121 images with a wrong word count the ceiling is 18.5 against 29.6 for the corrector.
- **Choice among candidates costs as much as boundaries.** The decoder is 8.4 points below its own ceiling in Grade 1 (37.1 vs 45.5) and 11.8 in Grade 2.
- **Grade 2 is too small to separate anything.** With oracle boundaries the decoder ties the corrector (39.6 vs 40.4), but the detected-boundary gap was already not significant on 44 images.

So the corrector's Grade 1 lead on photos has three parts of similar size: boundaries (at most 4.4 points), readings outside the candidate list, and choice among candidates. The earlier explanation ("the corrector repairs split and merged words") was too narrow. A wider or noise-aware candidate generator for heavily corrupted words would be the lever with the most room; boundary repair alone is not worth building.

Step 2 and 3 of the plan (boundary hypotheses in the joint decoder, tuning, QA check) were not run, as the diagnosis said to stop.

## Commands

```
sbatch -t 01:00:00 scripts/gpu_run.sbatch python scripts/realimg_boundary_diag.py --root exp/nc/g1 --dev exp/nc/g1/dev/e123_Qwen3-1.7B.json --token exp/vocab/v2/g1_scratch_local_nonw_mix   # job 613144; G2 likewise, job 613145
python -m pytest -q tests/test_boundaries.py
```
Job 613144 shows FAILED in sacct: the usual vLLM abort at shutdown, after the result file was written.

Commit 6c6c690 (`brltok/boundaries.py`, `tests/test_boundaries.py`, `scripts/realimg_boundary_diag.py`). GPU time: 0.06 GPU-hours (two jobs, 1.5 and 1.9 minutes).
