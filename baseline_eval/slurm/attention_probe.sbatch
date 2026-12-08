#!/bin/bash
# Attention probe plus FLOP-counted baselines for one answer model on one GPU.
# Submit from baseline_eval/ (create logs/ first):
#   sbatch slurm/attention_probe.sbatch [qwen|gemma|qwen2-audio] [layout]
# layout is model-default (the default), audio-first or transcript-audio-question.
# A non-default layout only reruns the probe, into results/attention_probe/<key>-<layout>.
# Override the account or cluster on the command line if needed, for example
#   sbatch --account=PAS2836 --clusters=ascend slurm/attention_probe.sbatch gemma audio-first
#SBATCH --job-name=adamoss-attention-probe
#SBATCH --account=PAS3239
#SBATCH --clusters=ascend
#SBATCH --partition=nextgen
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail

KEY="${1:-qwen}"
LAYOUT="${2:-model-default}"
case "$KEY" in
    qwen) MODEL_ID="Qwen/Qwen2.5-Omni-7B"; GRADED="qwen-full-231"; FLOPS="qwen-flops-231" ;;
    gemma) MODEL_ID="google/gemma-4-E4B-it"; GRADED="gemma-full-231"; FLOPS="gemma-flops-231" ;;
    # Qwen2-Audio has no earlier graded run: it is answered once, with FLOPs, then judged.
    qwen2-audio) MODEL_ID="Qwen/Qwen2-Audio-7B-Instruct"; GRADED="qwen2-audio-full-231"; FLOPS="$GRADED" ;;
    *) echo "Unknown model key: $KEY" >&2; exit 1 ;;
esac

module load python/3.12
source .venv/bin/activate
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader

if [ "$LAYOUT" != "model-default" ]; then
    PROBE="results/attention_probe/$KEY-$LAYOUT"
    python -m adamoss.attention_probe --model-id "$MODEL_ID" --layout "$LAYOUT" --output-dir "$PROBE"
    python -m adamoss.drop_weaker --probe-dir "$PROBE" --model-key "$KEY"
    exit 0
fi

PROBE="results/attention_probe/$KEY"
python -m adamoss.attention_probe --model-id "$MODEL_ID" --output-dir "$PROBE"
python -m adamoss.infer --run-model --count-flops --model-id "$MODEL_ID" --run-dir "results/baselines/$FLOPS"
if [ "$KEY" = "qwen2-audio" ]; then
    python -m adamoss.score --run-dir "results/baselines/$GRADED"
fi
python -m adamoss.attention_signal --probe-dir "$PROBE" --baseline-dir "results/baselines/$GRADED"
python -m adamoss.attention_router_study --model-key "$KEY"
python -m adamoss.drop_weaker --probe-dir "$PROBE" --model-key "$KEY"
