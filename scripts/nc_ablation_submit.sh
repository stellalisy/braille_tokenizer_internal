#!/bin/bash
# Decoder component ablation (docs/reports/decoder_ablation.md): decode and answer variants b, c, d for
# reader seed 0, both grades, GSM8K and CommonsenseQA test, clean and 10% flips / writing / OCR.
# Variant a (pipe_nctop) and the full decoder (pipe_ncjoint) already exist in exp/nc/g{g}/qa_qwen_8k.
# usage: bash scripts/nc_ablation_submit.sh {decode|timing|answer}
set -e
R=/gpfs/projects/stf/stelli/braille_tokenizer_internal
L=/gpfs/scrubbed/stelli/braille/logs
cd $R
S="sbatch --parsable -o $L/abl-%j.out"
Q="--model Qwen/Qwen3-1.7B --revision 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
case $1 in
  decode)
    for g in 1 2; do
      D=exp/nc/g$g
      $S -t 01:30:00 -J abl-bc-g$g scripts/gpu_run.sbatch python scripts/nc_ablation_decode.py --root $D --variants b,c --out $D/inputs_abl --check $D/inputs_qwen
      for c in p0 p10 w10 o10; do
        $S -t 02:30:00 -J abl-d-g$g-$c scripts/gpu_run.sbatch python scripts/nc_ablation_decode.py --root $D --variants d --out $D/inputs_abl --conds $c --check $D/inputs_qwen
      done
    done ;;
  timing)   # all variants on the same first 100 items per cell, nothing written but the timing file
    for g in 1 2; do
      D=exp/nc/g$g
      $S -t 01:30:00 -J abl-time-g$g scripts/gpu_run.sbatch python scripts/nc_ablation_decode.py --root $D --variants b,c,d,e --out $D/inputs_abl --limit 100 --check $D/inputs_qwen
    done ;;
  answer)   # the existing answering command at 8192 tokens (scripts/answer_8k.sh)
    for g in 1 2; do
      D=exp/nc/g$g
      c=""; for v in b c d; do for n in p0 p10 w10 o10; do c="$c,pipe_nc${v}_g${g}_$n"; done; done
      $S -t 01:00:00 -J abl-qa-g$g scripts/gpu_run.sbatch python scripts/phaseA_eval.py $Q --inputs $D/inputs_abl --out $D/qa_abl_8k --conditions ${c#,} --max-tokens 8192 --max-model-len 10240
    done ;;
esac
