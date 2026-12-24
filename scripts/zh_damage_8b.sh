#!/bin/bash -l
# Chinese damage track with Qwen3-8B as the print prior: rescore the stored 64 candidates of the
# damage-trained reader (no new beam, no training). usage: sbatch ... scripts/zh_damage_8b.sh
set -uo pipefail
source /gpfs/projects/stf/stelli/braille_tokenizer_internal/scripts/env.sh
R=/gpfs/projects/stf/stelli/braille_tokenizer_internal
cd $R
deactivate 2>/dev/null || true
source "$BRL_SCRATCH/venv-vllm/bin/activate"
PATH=$(echo "$PATH" | tr ":" "\n" | while read -r d; do [ -r "$d" ] && [ -x "$d" ] && echo "$d"; done | paste -sd:); export PATH
F=exp/zh/damage/reader/k64/features
REV=b968826d9c46dd6066d109eabc6255188de91218
[ -s $F/dev_mixed_Qwen3-8B.jsonl ] || python scripts/zh_rescore.py --dir $F --split dev --conds mixed --llm Qwen/Qwen3-8B --llm-revision $REV || exit 1
for b in 10per fulltone; do
  cs=${b}_clean,${b}_w5,${b}_w10,${b}_o5,${b}_o10
  [ -s $F/test_${b}_o10_Qwen3-8B.jsonl ] || python scripts/zh_rescore.py --dir $F --split test --conds $cs --llm Qwen/Qwen3-8B --llm-revision $REV || exit 1
done
echo DONE
