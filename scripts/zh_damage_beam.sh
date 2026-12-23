#!/bin/bash -l
# Candidates and features for damaged Chinese braille (vLLM venv; as scripts/zh_reader_seed_beam.sh).
# usage: zh_damage_beam.sh SPLIT CONDS K READER OUT TAG   (writes OUT/<SPLIT>_<cond>_Qwen3-1.7B.jsonl)
# Waits up to 2 h for the input files data/zh/damage/<SPLIT>_<cond>.jsonl (built by another job).
set -uo pipefail
source /gpfs/projects/stf/stelli/braille_tokenizer_internal/scripts/env.sh
R=/gpfs/projects/stf/stelli/braille_tokenizer_internal
cd $R
deactivate 2>/dev/null || true
source "$BRL_SCRATCH/venv-vllm/bin/activate"
PATH=$(echo "$PATH" | tr ":" "\n" | while read -r d; do [ -r "$d" ] && [ -x "$d" ] && echo "$d"; done | paste -sd:); export PATH
S=$1; CONDS=$2; K=$3; READER=$4; F=$5; TAG=$6
for c in ${CONDS//,/ }; do
  n=0; while [ ! -s data/zh/damage/${S}_$c.jsonl ] && [ $n -lt 120 ]; do sleep 60; n=$((n+1)); done
  [ -s data/zh/damage/${S}_$c.jsonl ] || { echo "missing input data/zh/damage/${S}_$c.jsonl"; exit 1; }
done
sleep 20   # let a file that just appeared finish being written
mkdir -p $F
M=$F/${S}_${TAG}_Qwen3-1.7B_meta.json
[ -f $M ] || python scripts/zh_features.py --split $S --conds $CONDS --k $K --out $F --reader $READER \
  --cell-lm exp/zh/cell_lm/model.pt --meta-tag $TAG || echo "zh_features exited nonzero"
[ -f $M ] || exit 1
echo DONE
