#!/bin/bash
# Run an audio-only evaluation and score it on one GPU on OSC Ascend. Submit from baseline_eval/
# (create logs/ first). The audio must already be prepared with adamoss.prepare_audio.
#
# Audio LLM, audio-only setting (no transcript):
#   sbatch slurm/run_audio_only_eval.sbatch llm <run-name> <audio-llm-id>
# Whisper -> text LLM cascade (audio only, through ASR text):
#   sbatch slurm/run_audio_only_eval.sbatch asr <run-name> <text-llm-id> [asr-id]
#SBATCH --job-name=adamoss-audio
#SBATCH --account=PAS3239
#SBATCH --clusters=ascend
#SBATCH --partition=nextgen
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=60G
#SBATCH --time=00:50:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail

MODE="${1:?mode required: llm or asr}"
RUN_DIR="results/baselines/${2:?run name required}"
MODEL_ID="${3:?model id required}"
module load python/3.12
source .venv/bin/activate

CACHE_DIR=/fs/scratch/PAS3239/group_11/huggingface
export HF_HUB_CACHE="${HF_HUB_CACHE:-$CACHE_DIR/hub}"
export HF_XET_CACHE="${HF_XET_CACHE:-$CACHE_DIR/xet}"
mkdir -p "$HF_HUB_CACHE" "$HF_XET_CACHE"

python -c "import torch; assert torch.cuda.is_available(), 'No usable GPU'; print(torch.cuda.get_device_name(0))"

case "$MODE" in
  llm) python -m adamoss.infer --run-model --run-dir "$RUN_DIR" --model-id "$MODEL_ID" --settings audio_only ;;
  asr) python -m adamoss.infer_asr --run-dir "$RUN_DIR" --llm-id "$MODEL_ID" ${4:+--asr-id "$4"} ;;
  *) echo "mode must be llm or asr" >&2; exit 1 ;;
esac
python -m adamoss.score --run-dir "$RUN_DIR"
