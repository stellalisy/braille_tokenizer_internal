#!/bin/bash
# Phase C full runs, seed 0, both grades. Usage: bash submit_full.sh [seed]
set -euo pipefail
cd /gpfs/projects/stf/stelli/braille_tokenizer_internal
S=${1:-0}
M=/gpfs/scrubbed/stelli/braille/phaseC_models
E8="--max-tokens 8192 --max-model-len 10240"
for g in 1 2; do
  # T4
  r=exp/phaseC/g${g}_t4_s$S
  t=$(sbatch --parsable -t 03:00:00 -J pc-t4-$g scripts/phaseB.sbatch py scripts/phasec_train.py --mode t4 --grade $g --seed $S --out $r 2>/dev/null)
  e=$(sbatch --parsable -t 04:00:00 -J pc-t4e-$g --dependency=afterok:$t scripts/gpu_run.sbatch python scripts/phasec_eval.py --run $r --conditions g${g}_p0,g${g}_p10 2>/dev/null)
  echo "$r $t $e"
  # stage-2 LoRA on the T3 E2 table of the same seed
  r=exp/phaseC/g${g}_t3_e2_lora_s$S
  t=$(sbatch --parsable -t 03:00:00 -J pc-lora-$g scripts/phaseB.sbatch py scripts/phasec_train.py --mode lora --grade $g --seed $S --init-table exp/phaseB/train/g${g}_t3_e2_s$S/table.pt --out $r 2>/dev/null)
  m=$(sbatch --parsable -t 00:30:00 -J pc-lorm-$g --dependency=afterok:$t scripts/phaseB.sbatch py scripts/phasec_merge.py --run $r --out $M/g${g}_t3_e2_lora_s$S 2>/dev/null)
  e=$(sbatch --parsable -t 04:00:00 -J pc-lorae-$g --dependency=afterok:$m scripts/gpu_run.sbatch python scripts/phasec_eval.py --run $r --merged $M/g${g}_t3_e2_lora_s$S --conditions g${g}_p0,g${g}_p10 2>/dev/null)
  p=$(sbatch --parsable -t 03:00:00 -J pc-lorap-$g --dependency=afterok:$m scripts/gpu_run.sbatch python scripts/phaseA_eval.py --model $M/g${g}_t3_e2_lora_s$S --inputs data/phaseA --out $r/eval_print --conditions print $E8 2>/dev/null)
  echo "$r $t $m $e $p"
  # plain LoRA baseline, stock tokenizer, Braille ASCII
  r=exp/phaseC/g${g}_plain_lora_s$S
  t=$(sbatch --parsable -t 04:00:00 -J pc-plain-$g scripts/phaseB.sbatch py scripts/phasec_train.py --mode plain --grade $g --seed $S --out $r 2>/dev/null)
  m=$(sbatch --parsable -t 00:30:00 -J pc-plnm-$g --dependency=afterok:$t scripts/phaseB.sbatch py scripts/phasec_merge.py --run $r --out $M/g${g}_plain_lora_s$S 2>/dev/null)
  e=$(sbatch --parsable -t 04:00:00 -J pc-plne-$g --dependency=afterok:$m scripts/gpu_run.sbatch python scripts/phaseA_eval.py --model $M/g${g}_plain_lora_s$S --inputs data/phaseA --out $r/eval --conditions print,g${g}_ascii_p0,g${g}_ascii_p10 $E8 2>/dev/null)
  echo "$r $t $m $e"
done
