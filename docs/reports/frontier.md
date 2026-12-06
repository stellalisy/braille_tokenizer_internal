# Frontier-scale model as answerer and reader (2026-12-05)

Report for merging into NOTES.md, RESULTS.md and the paper. Seed 0, greedy, same prompts, extraction and
scoring as `scripts/phaseA_eval.py` (thinking off; CommonsenseQA choice scoring), 8,192 new tokens.

**Model.** `Qwen/Qwen3-235B-A22B-Instruct-2507-FP8`, revision e156cb4efae43fbee1a1ab073f946a1377e6b969
(Apache-2.0, 236 GB), the strongest open instruct model that fits one job: 4 H200, tensor parallel 4,
vLLM 0.34. It is a non-thinking instruct model. Llama 3.3 70B (cached) was the fallback and was not
needed. vLLM's FP8 MoE and FlashInfer paths JIT-compile with nvcc, so `scripts/frontier_run.sbatch` sets
`CUDA_HOME=/gpfs/software/cuda/13.0.0` (torch is cu130). Runs: `exp/frontier/`; per-item details files
in each run directory for bootstrap intervals.

## 1. As answerer: a much stronger model does not fix noisy braille on its own; the decoder still helps

CommonsenseQA / GSM8K accuracy, Qwen3-235B answering. Print: 88.5 / 96.4.
"NC joint (Llama)" and "(Qwen)": our revision 3 joint decodings with Llama 3.1 8B or Qwen3-1.7B as print
prior (`exp/nc/g*/inputs_{llama,qwen}`), unchanged. "LLM fix": Qwen3-235B first corrects the liblouis
reading (`scripts/baseline_llmfix.py` v2 prompt), then answers.

| Grade | Input | liblouis | LLM fix (235B) | NC joint (Llama 8B prior) | NC joint (Qwen 1.7B prior) |
|---|---|---|---|---|---|
| 1 | clean | 88.5 / 96.6 | 86.5 / 94.9 | 88.0 / 91.3 | 88.4 / 93.9 |
| 1 | 10% flips | 63.9 / 45.6 | 72.4 / 44.7 | **85.1 / 74.2** | 84.3 / 72.3 |
| 1 | 10% writing | 67.4 / 48.7 | 76.2 / 49.0 | 83.8 / **71.7** | **84.3** / 71.1 |
| 1 | 10% OCR | 70.3 / 51.0 | 77.2 / 52.5 | **80.3 / 66.8** | 77.6 / 64.4 |
| 2 | clean | 88.4 / 96.2 | 86.1 / 94.5 | 88.3 / 93.1 | 88.5 / 93.6 |
| 2 | 10% flips | 57.9 / 44.0 | 65.9 / 43.1 | **84.5 / 73.5** | **84.5** / 72.3 |
| 2 | 10% writing | 61.6 / 44.6 | 70.3 / 46.3 | **83.2 / 70.0** | **83.2** / 68.5 |
| 2 | 10% OCR | 63.9 / 50.3 | 74.1 / 50.2 | **78.1 / 65.5** | 77.9 / 65.0 |

- **Scale alone does not close the noise gap.** On liblouis output at 10% noise the 235B model scores
  44 to 51 on GSM8K against 96.4 in print, a loss of about half, much like the 1.7B and 8B models.
- **The decoder's gain survives a 30x stronger answerer.** Our decodings (made with small LLMs as print
  prior) lift noisy GSM8K to 64 to 74 and CommonsenseQA to 78 to 85; they recover 55 to 87% of the
  pipeline's CommonsenseQA loss and 33 to 56% of its GSM8K loss (Llama-prior decodings), close to the
  shares measured with the small answerers.
- **The 235B model correcting liblouis output is a weak baseline.** It helps CommonsenseQA (+7 to +10
  points over liblouis) but not GSM8K (-1 to +1.7), and costs 1.7 to 2.3 points on clean input. Our
  decoder (Llama-prior decodings) beats it on every noisy input, by 3 to 19 points on CommonsenseQA and
  14 to 30 on GSM8K.
- **The clean GSM8K cost of the decoder persists** with the large answerer (91.3 to 93.9 against 96.2 to
  96.6 for liblouis).

## 2. As reader: the 235B model partly reads braille directly

Answering straight from the braille question (BrailleBench G-EN prompts, `data/phaseA`), CommonsenseQA /
GSM8K; print 88.8 / 96.6:

| Input | Clean | 10% flips |
|---|---|---|
| G1 Braille ASCII | 84.9 / 75.1 | 63.1 / 38.7 |
| G1 Unicode | 59.7 / 78.6 | 40.4 / 38.1 |
| G2 Braille ASCII | 32.3 / 47.9 | 22.5 / 18.3 |
| G2 Unicode | 30.6 / 63.2 | 20.5 / 22.1 |

- Unlike the 1.7B and 8B models (0 to 5% on GSM8K from Unicode braille), the 235B model reads clean
  Grade 1 braille well enough for 75 to 79% on GSM8K. Grade 2 contractions roughly halve that, and 10%
  dot flips halve it again. Every direct condition stays far below the liblouis pipeline (96 clean)
  and below our decoder under noise.
- GSM8K from Unicode braille truncates on up to 139 of 1,319 items (G2, 10% flips): the model loops
  trying to decode cells.

## 3. Real photos

On real photos, the 235B model correcting liblouis's reading beats our decoder, and the 235B model
transcribing the recognizer's cells directly matches it in Grade 1. Word accuracy against the print
label (401 BrailleBench photos read by the optical recognizer; scoring as `scripts/nc_realimg.py`):

| Reader | G1 (351 images, 727 words) | G2 (44 images, 609 words) |
|---|---|---|
| liblouis | 21.2 | 22.7 |
| Revision 2 token reader | 27.8 | 28.6 |
| Our decoder, joint + OCR channel (Qwen3-1.7B prior / Llama 3.1 8B prior; NOTES 2026-12-01) | 37.1 / 36.7 to 37.6 | 35.0 / 38.4 |
| 235B transcribes the detected Unicode cells directly (`exp/frontier/realimg`) | 37.8 | 23.2 |
| 235B corrects liblouis's reading (`exp/frontier/inputs_llmfix2/photos.json`) | **47.9** | **40.4** |

G1 by cell-error band, direct transcription / liblouis: 0-10% 89.1 / 76.6; 10-25% 70.8 / 40.4;
25-50% 34.0 / 13.5; 50%+ 6.6 / 2.1.

- **The strongest photo reader so far is the 235B model post-editing liblouis output** (47.9 vs 37.1 for
  our decoder in G1, 40.4 vs 35.0 to 38.4 in G2). Our decoder's print prior was a 1.7B or 8B model, so this
  compares a 235B corrector with small priors; using the 235B model as our decoder's print prior is the
  matching comparison and is not run.
- **Caveat: the labels favour a model that knows famous text.** Many BrailleBench photo labels are
  well-known lines ("the less we see, the more we see with our hearts"), so a large model can complete a
  garbled reading from memory, and it also invents text: the first G1 image ("the less we see", liblouis
  "tjie\\456/ess weseie") was "corrected" to "The quick brown fox jumps over the lazy dog."
- **Direct transcription is weak in Grade 2** (23.2, barely above liblouis): reading contractions from
  noisy cells without liblouis is hard even for the 235B model.
- Contrast with QA: on simulated noise the same 235B corrector barely helps GSM8K (section 1), while our
  decoder does. Photo text is short and often memorable; QA questions are long and novel.

## Commands

```
sbatch scripts/frontier_download.sh Qwen/Qwen3-235B-A22B-Instruct-2507-FP8
M="--model Qwen/Qwen3-235B-A22B-Instruct-2507-FP8 --revision e156cb4efae43fbee1a1ab073f946a1377e6b969 --tensor-parallel-size 4 --max-tokens 8192 --max-model-len 10240"
sbatch scripts/frontier_run.sbatch python scripts/phaseA_eval.py $M --inputs exp/frontier/inputs_answer --conditions print,pipe_g{1,2}_{p0,p10,w10,o10},pipe_ncjoint{l,q}_g{1,2}_{...} --out exp/frontier/answer
sbatch scripts/frontier_run.sbatch python scripts/phaseA_eval.py $M --inputs data/phaseA --conditions print,g{1,2}_{unicode,ascii}_{p0,p10} --out exp/frontier/direct
sbatch scripts/frontier_run.sbatch bash -c "python scripts/baseline_llmfix.py --model ... --revision ... --tensor-parallel-size 4 --out exp/frontier/inputs_llmfix2 && python scripts/phaseA_eval.py $M --inputs exp/frontier/inputs_llmfix2 --conditions print,pipe_llmfix2_g{1,2}_{...} --out exp/frontier/answer_llmfix2"
sbatch scripts/frontier_run.sbatch python scripts/frontier_transcribe.py --model ... --revision ... --tensor-parallel-size 4 --out exp/frontier/realimg
```
`exp/frontier/inputs_answer` holds symlinks (print and pipe_g* from data/v2inputs; pipe_ncjointl/q from
exp/nc/g*/inputs_llama|inputs_qwen pipe_ncjoint_*), see its manifest.json.

Commits: 9649ae0, 397f98a (adds `--tensor-parallel-size`, default 1, to phaseA_eval.py and
baseline_llmfix.py), the SIGPIPE fix to frontier_run.sbatch, and this report.

GPU time: 38.3 GPU-hours (4 GPUs per job; wall times: answerer 4.2 h, direct 2.6 h, LLM fix 2.0 h, photos 0.26 h, two smoke runs
0.5 h; the download job was CPU only).

## Not done
- Qwen3-235B as the print prior inside our decoder (the matching comparison for the photo result).
- Bootstrap intervals (details files are in place).
