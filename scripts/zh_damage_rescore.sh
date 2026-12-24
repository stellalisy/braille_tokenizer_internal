#!/bin/bash -l
# Rescore stored candidates of the damage-trained Chinese reader with Qwen3-8B. usage: zh_damage_rescore.sh CONDS TAG
set -uo pipefail
source /gpfs/projects/stf/stelli/braille_tokenizer_internal/scripts/env.sh
cd /gpfs/projects/stf/stelli/braille_tokenizer_internal
deactivate 2>/dev/null || true
source "$BRL_SCRATCH/venv-vllm/bin/activate"
PATH=$(echo "$PATH" | tr ":" "\n" | while read -r d; do [ -r "$d" ] && [ -x "$d" ] && echo "$d"; done | paste -sd:); export PATH
python scripts/zh_rescore.py --dir exp/zh/damage/reader/k64/features --split test --conds $1 --llm Qwen/Qwen3-8B --llm-revision b968826d9c46dd6066d109eabc6255188de91218 || exit 1
echo DONE
