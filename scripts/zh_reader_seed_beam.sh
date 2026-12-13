#!/bin/bash -l
# Candidates of a reseeded Chinese reader: beam, features, and the 8B print prior (vLLM venv).
# usage: zh_reader_seed_beam.sh SEED K SPLIT   (outputs under exp/zh/seeds/s<SEED>/k<K>/features)
set -uo pipefail
source /gpfs/projects/stf/stelli/braille_tokenizer_internal/scripts/env.sh
R=/gpfs/projects/stf/stelli/braille_tokenizer_internal
cd $R
deactivate 2>/dev/null || true
source "$BRL_SCRATCH/venv-vllm/bin/activate"
PATH=$(echo "$PATH" | tr ":" "\n" | while read -r d; do [ -r "$d" ] && [ -x "$d" ] && echo "$d"; done | paste -sd:); export PATH
SEED=$1; K=$2; S=$3; D=exp/zh/seeds/s$SEED; F=$D/k$K/features
mkdir -p $F
[ -f $F/${S}_Qwen3-1.7B_meta.json ] || python scripts/zh_features.py --split $S --k $K --out $F \
  --reader $D/reader/model.pt --cell-lm $D/cell_lm/model.pt || echo "zh_features exited nonzero"
[ -f $F/${S}_Qwen3-1.7B_meta.json ] || exit 1
[ -f $F/${S}_Qwen3-8B_meta.json ] || python scripts/zh_rescore.py --dir $F --split $S --llm Qwen/Qwen3-8B \
  --llm-revision b968826d9c46dd6066d109eabc6255188de91218 || exit 1
echo DONE
