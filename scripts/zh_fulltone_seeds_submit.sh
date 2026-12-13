#!/bin/bash
# 100%-tone test set for LoRA seeds 1 and 2, then intervals of our reader (beam 16, seed 0) against the three-seed LoRA average.
# Usage: bash scripts/zh_fulltone_seeds_submit.sh
set -e
R=/gpfs/projects/stf/stelli/braille_tokenizer_internal
L=/gpfs/scrubbed/stelli/braille/logs
cd $R
for s in 1.7b 8b; do
  ids=""
  for k in 1 2; do
    run=exp/zh/lora/q${s}_ascii_12k_s$k
    cp -n $run/test.json $run/test_before_fulltone.json
    j=$(sbatch --parsable -A argon -p gpu-h200 --gres=gpu:1 -c 4 --mem=48G -t 00:30:00 -J zft-ev-$s-s$k -o $L/zft-ev-$s-s$k-%j.out --wrap "cd $R && source scripts/env.sh && python scripts/zh_lora.py eval --run $run --split test --conds 10per,notone,fulltone" | tail -1)
    ids="$ids:$j"
  done
  m=Qwen3-1.7B; [ $s = 8b ] && m=Qwen3-8B
  base=exp/zh/lora/q${s}_ascii_12k
  sbatch --dependency=afterok$ids -A argon -p gpu-h200 --gres=gpu:0 -c 2 --mem=8G -t 00:20:00 -J zft-ci-$s -o $L/zft-ci-$s-%j.out --wrap "cd $R && source scripts/env.sh && python scripts/zh_lora.py ci --no-bleu --cond fulltone=exp/zh/lora/fulltone/test_10per_${m}_reader+channel+braille+llm.jsonl --system seed0=$base --system avg3=$base,${base}_s1,${base}_s2 --out exp/zh/lora/ci_seeds_fulltone_$s.json" | tail -1
done
