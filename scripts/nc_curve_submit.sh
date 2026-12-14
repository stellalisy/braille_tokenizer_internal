#!/bin/bash
# Noise-rate curve at 2% and 5% (docs/reports/decoder_ablation.md): full decoder (variant e), pipeline and
# the noise-trained plain LoRA on data/curve_inputs (scripts/nc_curve_inputs.py). Reader seed 0, Qwen3-1.7B.
# usage: bash scripts/nc_curve_submit.sh {decode|baselines|answer}
set -e
R=/gpfs/projects/stf/stelli/braille_tokenizer_internal
L=/gpfs/scrubbed/stelli/braille/logs
cd $R
S="sbatch --parsable -o $L/curve-%j.out"
Q="--model Qwen/Qwen3-1.7B --revision 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
T="--max-tokens 8192 --max-model-len 10240"
CONDS="p2 p5 w2 w5 o2 o5"
case $1 in
  decode)     # the full decoder; nc_ablation_decode.py variant e reproduces the stored full-decoder outputs
    for g in 1 2; do for c in $CONDS; do
      $S -t 03:00:00 -J cur-dec-g$g-$c scripts/gpu_run.sbatch python scripts/nc_ablation_decode.py --root exp/nc/g$g --variants e --inputs data/curve_inputs --conds $c --out exp/nc/g$g/inputs_curve
    done; done ;;
  baselines)  # pipeline (flips re-answered with the current code; 2% writing and OCR new) and the LoRA seeds
    c=""; for g in 1 2; do for n in p2 p5 w2 o2; do c="$c,pipe_g${g}_$n"; done; done
    $S -t 01:00:00 -J cur-pipe scripts/gpu_run.sbatch python scripts/phaseA_eval.py $Q --inputs data/curve_inputs --out exp/nc/curve/pipe_8k --conditions ${c#,} $T
    for g in 1 2; do for s in 0 1 2; do
      c=""; for n in $CONDS; do c="$c,g${g}_ascii_$n"; done
      $S -t 03:00:00 -J cur-lora-g${g}s$s scripts/gpu_run.sbatch python scripts/phaseA_eval.py --model /gpfs/scrubbed/stelli/braille/phaseC_models/g${g}_plainnz_lora_s$s --inputs data/curve_inputs --out exp/phaseC/g${g}_plainnz_lora_s$s/eval_curve --conditions ${c#,} $T
    done; done ;;
  answer)
    for g in 1 2; do
      c=""; for n in $CONDS; do c="$c,pipe_nce_g${g}_$n"; done
      $S -t 01:00:00 -J cur-qa-g$g scripts/gpu_run.sbatch python scripts/phaseA_eval.py $Q --inputs exp/nc/g$g/inputs_curve --out exp/nc/g$g/qa_curve_8k --conditions ${c#,} $T
    done ;;
esac
