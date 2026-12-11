#!/bin/bash
# Noise-trained plain LoRA baseline, writing/OCR-noise evals of the plain LoRA models, and their refusal check.
# Run from the repo root: bash scripts/phasec_noise_submit.sh
set -u
R=$(pwd)
M=/gpfs/scrubbed/stelli/braille/phaseC_models
L=/gpfs/scrubbed/stelli/braille/logs
E8="--max-tokens 8192 --max-model-len 10240"
prep=$(sbatch --parsable -A argon -p gpu-h200 --gres=gpu:0 -c 4 --mem=16G -t 00:30:00 -J pc-prep -o $L/pcprep-%j.out --wrap \
  "cd $R && source /gpfs/scrubbed/stelli/braille/venv/bin/activate && python -m pytest -q tests/test_mixed_noiser.py tests/test_braille_noise.py tests/test_noise_segments.py && python scripts/phasec_noise_inputs.py --out data/phaseC_inputs" 2>/dev/null)
echo prep $prep
for g in 1 2; do
  r=exp/phaseC/g${g}_plainnz_lora_s0
  t=$(sbatch --parsable -t 04:00:00 -J pc-nz-$g --dependency=afterok:$prep scripts/phaseB.sbatch py scripts/phasec_train.py --mode plain --grade $g --seed 0 --train-noise 0.15 --brf-lower --out $r 2>/dev/null)
  m=$(sbatch --parsable -t 00:30:00 -J pc-nzm-$g --dependency=afterok:$t scripts/phaseB.sbatch py scripts/phasec_merge.py --run $r --out $M/g${g}_plainnz_lora_s0 2>/dev/null)
  e=$(sbatch --parsable -t 04:00:00 -J pc-nze-$g --dependency=afterok:$m scripts/gpu_run.sbatch python scripts/phaseA_eval.py --model $M/g${g}_plainnz_lora_s0 --inputs data/phaseC_inputs --out $r/eval --conditions print,g${g}_ascii_p0,g${g}_ascii_p10,g${g}_ascii_w10,g${g}_ascii_o10 $E8 2>/dev/null)
  f=$(sbatch --parsable -t 01:00:00 -J pc-nzr-$g --dependency=afterok:$m scripts/gpu_run.sbatch python scripts/refusal_embed_eval.py --mode stock --format ascii --brf-lower --model $M/g${g}_plainnz_lora_s0 --conditions print,g${g}_p0,g${g}_p10,g${g}_w10,g${g}_o10 --out exp/refusal/embed/plainnz_lora_g$g 2>/dev/null)
  echo g$g train $t merge $m eval $e refusal $f
  for v in plain plain03; do
    w=$(sbatch --parsable -t 02:00:00 -J pc-wo-$v-$g --dependency=afterok:$prep scripts/gpu_run.sbatch python scripts/phaseA_eval.py --model $M/g${g}_${v}_lora_s0 --inputs data/phaseC_inputs --out exp/phaseC/g${g}_${v}_lora_s0/eval_wo --conditions g${g}_ascii_w10,g${g}_ascii_o10 $E8 2>/dev/null)
    echo g$g $v eval_wo $w
  done
  q=$(sbatch --parsable -t 01:00:00 -J pc-ref-$g scripts/gpu_run.sbatch python scripts/refusal_embed_eval.py --mode stock --format ascii --model $M/g${g}_plain_lora_s0 --conditions print,g${g}_p0,g${g}_p10,g${g}_w10,g${g}_o10 --out exp/refusal/embed/plain_lora_g$g 2>/dev/null)
  echo g$g refusal clean-trained $q
done
