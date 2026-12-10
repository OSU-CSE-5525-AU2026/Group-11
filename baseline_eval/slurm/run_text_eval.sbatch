#!/bin/bash
# Run a text-only baseline and score it on one GPU on OSC Ascend. Submit from baseline_eval/
# (create logs/ first):
#   sbatch slurm/run_text_eval.sbatch <run-name> <model-id> [kind]
# For example:
#   sbatch slurm/run_text_eval.sbatch qwen2.5-7b-instruct Qwen/Qwen2.5-7B-Instruct
#SBATCH --job-name=adamoss-text
#SBATCH --account=PAS3239
#SBATCH --clusters=ascend
#SBATCH --partition=nextgen
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail

RUN_DIR="results/baselines/${1:?run name required}"
MODEL_ID="${2:?model id required}"
module load python/3.12
source .venv/bin/activate

CACHE_DIR=/fs/scratch/PAS3239/group_11/huggingface
export HF_HUB_CACHE="${HF_HUB_CACHE:-$CACHE_DIR/hub}"
export HF_XET_CACHE="${HF_XET_CACHE:-$CACHE_DIR/xet}"
mkdir -p "$HF_HUB_CACHE" "$HF_XET_CACHE"

python -c "import torch; assert torch.cuda.is_available(), 'No usable GPU'; print(torch.cuda.get_device_name(0))"

python -m adamoss.infer_text --run-dir "$RUN_DIR" --model-id "$MODEL_ID" ${3:+--kind "$3"}
python -m adamoss.score --run-dir "$RUN_DIR"
