#!/bin/bash
# Seed variation of our Chinese reader: retrain the reader and the braille cell LM with another seed
# (seed 0 recipe, only --seed changed), redo the 64-candidate beam on dev and test, rescore with the
# 8B prior, re-tune the four weights on dev (scripts/zh_eval.py, same grid), and compare the
# seed-averaged reader with the seed-averaged LoRA.
# usage: bash scripts/zh_reader_seeds_submit.sh [seeds, default "1 2"]
set -e
R=/gpfs/projects/stf/stelli/braille_tokenizer_internal
L=/gpfs/scrubbed/stelli/braille/logs
cd $R
SEEDS=${1:-"1 2"}
K=64
G="-A argon -p gpu-h200 --qos=normal --gres=gpu:1 -c 8 --mem=100G"
C="-A argon -p gpu-h200 --gres=gpu:0 -c 4 --mem=32G"
evals=""
for s in $SEEDS; do
  D=exp/zh/seeds/s$s
  mkdir -p $D
  jr=$(sbatch --parsable --time=04:00:00 -J zrs-reader-s$s -o $L/zrs-%j.out scripts/phaseB.sbatch py scripts/zh_train.py --task reader --out $D/reader --seed $s)
  jc=$(sbatch --parsable --time=01:00:00 -J zrs-celllm-s$s -o $L/zrs-%j.out scripts/phaseB.sbatch py scripts/zh_train.py --task cell_lm --out $D/cell_lm --steps 20000 --batch 64 --lr 3e-4 --eval-every 2000 --seed $s)
  jd=$(sbatch --parsable $G -t 03:00:00 --dependency=afterok:$jr:$jc -J zrs-beam-dev-s$s -o $L/zrs-%j.out scripts/zh_reader_seed_beam.sh $s $K dev)
  jt=$(sbatch --parsable $G -t 04:00:00 --dependency=afterok:$jr:$jc -J zrs-beam-test-s$s -o $L/zrs-%j.out scripts/zh_reader_seed_beam.sh $s $K test)
  je=$(sbatch --parsable $C -t 01:00:00 --dependency=afterok:$jd:$jt -J zrs-eval-s$s -o $L/zrs-%j.out --wrap "source scripts/env.sh; cd $R; python scripts/zh_eval.py --dir $D/k$K/features --llm Qwen3-1.7B && python scripts/zh_eval.py --dir $D/k$K/features --llm Qwen3-8B")
  echo "seed $s: reader $jr cell_lm $jc beam dev $jd test $jt eval $je"
  evals="$evals:$je"
done
f="reader+channel+braille+llm.jsonl"
ci=""
for pair in 1.7b=Qwen3-1.7B 8b=Qwen3-8B; do
  z=${pair%%=*}; m=${pair##*=}
  o10=exp/zh/beam/k$K/test_10per_${m}_$f; o0=exp/zh/beam/k$K/test_notone_${m}_$f
  for s in $SEEDS; do o10=$o10,exp/zh/seeds/s$s/k$K/test_10per_${m}_$f; o0=$o0,exp/zh/seeds/s$s/k$K/test_notone_${m}_$f; done
  l=exp/zh/lora/q${z}_ascii_12k
  ci="$ci python scripts/zh_lora.py ci --no-bleu --cond 10per=$o10 --cond notone=$o0 --system lora3=$l,${l}_s1,${l}_s2 --system lora_s0=$l --out exp/zh/seeds/ci_k${K}_$z.json &&"
done
jci=$(sbatch --parsable $C -t 00:40:00 --dependency=afterok$evals -J zrs-ci -o $L/zrs-%j.out --wrap "source scripts/env.sh; cd $R; $ci echo DONE")
echo "ci $jci"
