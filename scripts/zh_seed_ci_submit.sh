#!/bin/bash
# Paired intervals of our Chinese reader (beam 16 and 64) against the three-seed LoRA average.
# Usage: bash scripts/zh_seed_ci_submit.sh
set -e
R=/gpfs/projects/stf/stelli/braille_tokenizer_internal
L=/gpfs/scrubbed/stelli/braille/logs
cd $R
sub() {  # size tag, LLM name in file names, optional dependency
  s=$1; m=$2; dep=$3
  runs=exp/zh/lora/q${s}_ascii_12k,exp/zh/lora/q${s}_ascii_12k_s1,exp/zh/lora/q${s}_ascii_12k_s2
  sys="--system seed0=exp/zh/lora/q${s}_ascii_12k --system seed1=exp/zh/lora/q${s}_ascii_12k_s1 --system seed2=exp/zh/lora/q${s}_ascii_12k_s2 --system avg3=$runs"
  f="reader+channel+braille+llm.jsonl"
  sbatch $dep -A argon -p gpu-h200 --gres=gpu:0 -c 2 --mem=8G -t 00:25:00 -J zl-seedci-$s -o $L/zl-seedci-$s-%j.out --wrap "cd $R && source scripts/env.sh && \
python scripts/zh_lora.py ci --no-bleu --cond 10per=exp/zh/test_10per_${m}_$f --cond notone=exp/zh/test_notone_${m}_$f $sys --out exp/zh/lora/ci_seeds_k16_$s.json && \
python scripts/zh_lora.py ci --no-bleu --cond 10per=exp/zh/beam/k64/test_10per_${m}_$f --cond notone=exp/zh/beam/k64/test_notone_${m}_$f $sys --out exp/zh/lora/ci_seeds_k64_$s.json"
}
sub 1.7b Qwen3-1.7B ""
sub 8b Qwen3-8B "--dependency=afterok:624454:624455:624460:624461"
