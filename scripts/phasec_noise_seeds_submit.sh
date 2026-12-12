#!/bin/bash
# Seeds 1 and 2 of the noise-trained plain LoRA baseline (seed 0: scripts/phasec_noise_submit.sh).
# Run from the repo root: bash scripts/phasec_noise_seeds_submit.sh
set -u
M=/gpfs/scrubbed/stelli/braille/phaseC_models
E8="--max-tokens 8192 --max-model-len 10240"
for s in 1 2; do
for g in 1 2; do
  r=exp/phaseC/g${g}_plainnz_lora_s$s
  t=$(sbatch --parsable -t 04:00:00 -J pc-nz-$g-s$s scripts/phaseB.sbatch py scripts/phasec_train.py --mode plain --grade $g --seed $s --train-noise 0.15 --brf-lower --out $r 2>/dev/null)
  m=$(sbatch --parsable -t 00:30:00 -J pc-nzm-$g-s$s --dependency=afterok:$t scripts/phaseB.sbatch py scripts/phasec_merge.py --run $r --out $M/g${g}_plainnz_lora_s$s 2>/dev/null)
  e=$(sbatch --parsable -t 04:00:00 -J pc-nze-$g-s$s --dependency=afterok:$m scripts/gpu_run.sbatch python scripts/phaseA_eval.py --model $M/g${g}_plainnz_lora_s$s --inputs data/phaseC_inputs --out $r/eval --conditions print,g${g}_ascii_p0,g${g}_ascii_p10,g${g}_ascii_w10,g${g}_ascii_o10 $E8 2>/dev/null)
  echo s$s g$g train $t merge $m eval $e
done
done
