#!/bin/bash
# Run inference and scoring on one GPU on OSC Ascend. Submit from baseline_eval/ (create logs/ first):
#   sbatch slurm/run_eval.sbatch [run-name] [model-id] [question-limit]
#SBATCH --job-name=adamoss-eval
#SBATCH --account=PAS3239
#SBATCH --clusters=ascend
#SBATCH --partition=nextgen
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=60G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail

RUN_DIR="results/baselines/${1:-qwen2.5-omni-7b}"
MODEL_ID="${2:-Qwen/Qwen2.5-Omni-7B}"
LIMIT_ARGS=()
if [[ -n "${3:-}" ]]; then
    LIMIT_ARGS=(--limit "$3")
fi

module load python/3.12
source .venv/bin/activate

CACHE_DIR=/fs/scratch/PAS3239/group_11/huggingface
export HF_HUB_CACHE="${HF_HUB_CACHE:-$CACHE_DIR/hub}"
export HF_XET_CACHE="${HF_XET_CACHE:-$CACHE_DIR/xet}"
mkdir -p "$HF_HUB_CACHE" "$HF_XET_CACHE"

printf 'Model: %s\n' "$MODEL_ID"
nvidia-smi
python - <<'PY'
import torch

print(f"PyTorch {torch.__version__}, CUDA build {torch.version.cuda}", flush=True)
if not torch.cuda.is_available():
    raise SystemExit("No usable CUDA GPU")
torch.ones(1, device="cuda")
torch.cuda.synchronize()
print(f"CUDA check passed on {torch.cuda.get_device_name(0)}")
PY

# All three settings run by default. To run fewer, set SETTINGS when submitting:
#   SETTINGS=audio_and_transcript sbatch slurm/run_eval.sbatch <run-name> <model-id>
python -m adamoss.infer --run-model --run-dir "$RUN_DIR" --model-id "$MODEL_ID" "${LIMIT_ARGS[@]}" ${SETTINGS:+--settings $SETTINGS}
python -m adamoss.score --run-dir "$RUN_DIR"
