#!/bin/bash -l
#SBATCH -A argon
#SBATCH -p gpu-h200
#SBATCH --qos=normal
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH -J frontier-dl
#SBATCH -o /gpfs/scrubbed/stelli/braille/logs/frontier-dl-%j.out
# Download the frontier model weights into the HF cache (scrubbed). Usage: sbatch scripts/frontier_download.sh <hf_id>
set -euo pipefail
source /gpfs/projects/stf/stelli/braille_tokenizer_internal/scripts/env.sh
deactivate 2>/dev/null || true
source "$BRL_SCRATCH/venv-vllm/bin/activate"
export HF_HUB_ENABLE_HF_TRANSFER=0
python - "$1" <<'PY'
import sys, time
from huggingface_hub import HfApi, snapshot_download
mid = sys.argv[1]
info = HfApi().model_info(mid, files_metadata=True)
size = sum((s.size or 0) for s in info.siblings)
print("model", mid, "revision", info.sha, "size_GB", round(size / 1e9, 1), flush=True)
t0 = time.time()
p = snapshot_download(mid, revision=info.sha, max_workers=8)
print("done", p, round(time.time() - t0), "s", flush=True)
PY
