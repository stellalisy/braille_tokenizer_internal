#!/bin/bash
# "Reading versus answering": the noise-trained plain LoRA (grade G, seed S) answers from print: the full
# decoder's readings at 0 and 10% (inputs_qwen), at 2 and 5% (inputs_curve), and the liblouis side of the
# gated system (inputs_gated_rules, scripts/nc_rva_inputs.py). Same answering command as everywhere else.
# usage: sbatch ... scripts/gpu_run.sbatch bash scripts/nc_rva_job.sh G S
G=$1; S=$2
M=/gpfs/scrubbed/stelli/braille/phaseC_models/g${G}_plainnz_lora_s$S
O=exp/phaseC/g${G}_plainnz_lora_s$S
T="--max-tokens 8192 --max-model-len 10240"
run() { echo "== $*"; python scripts/phaseA_eval.py "$@" $T || echo "exit $? (teardown abort is benign if result.json is complete)"; }
c=""; for n in p0 p10 w10 o10; do c="$c,pipe_ncjoint_g${G}_$n"; done
run --model $M --inputs exp/nc/g$G/inputs_qwen --out $O/eval_dec --conditions ${c#,}
c=""; for n in p2 p5 w2 w5 o2 o5; do c="$c,pipe_nce_g${G}_$n"; done
run --model $M --inputs exp/nc/g$G/inputs_curve --out $O/eval_dec_curve --conditions ${c#,}
run --model $M --inputs exp/nc/g$G/inputs_gated_rules --out $O/eval_gated_rules --conditions pipe_rules_g$G
