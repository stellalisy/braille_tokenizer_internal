#!/bin/bash -l
#SBATCH -A argon
#SBATCH -p gpu-h200
#SBATCH --qos=normal
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=400G
#SBATCH --time=08:00:00
#SBATCH -J frontier
#SBATCH -o /gpfs/scrubbed/stelli/braille/logs/frontier-%j.out
# Large-model inference (4 GPUs) in the vLLM env. vLLM's FP8 and FlashInfer paths JIT-compile with nvcc,
# so point CUDA_HOME at the CUDA 13.0 toolkit (torch is cu130). Usage: sbatch scripts/frontier_run.sbatch python scripts/x.py ...
set -euo pipefail
source /gpfs/projects/stf/stelli/braille_tokenizer_internal/scripts/env.sh
deactivate 2>/dev/null || true
source "$BRL_SCRATCH/venv-vllm/bin/activate"
export CUDA_HOME=/gpfs/software/cuda/13.0.0
export PATH="$CUDA_HOME/bin:$PATH"
PATH=$(echo "$PATH" | tr ":" "\n" | while read -r d; do [ -r "$d" ] && [ -x "$d" ] && echo "$d"; done | paste -sd:); export PATH
cd "$BRL_ROOT"
nvidia-smi --query-gpu=name --format=csv,noheader | head -1
"$@"
echo DONE
