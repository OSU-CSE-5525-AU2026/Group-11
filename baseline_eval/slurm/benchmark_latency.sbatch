#!/bin/bash
# Submit from baseline_eval/ after creating logs/ and preparing MELD audio.
# sbatch slurm/benchmark_latency.sbatch [output-directory] [benchmark flags...]
#SBATCH --job-name=adamoss-latency
#SBATCH --account=PAS3239
#SBATCH --clusters=ascend
#SBATCH --partition=nextgen
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=60G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail

OUTPUT_DIR="${1:-results/latency/osc-$SLURM_JOB_ID}"
if [[ $# -gt 0 ]]; then
    shift
fi
mkdir -p "$(dirname "$OUTPUT_DIR")"

module load python/3.12
source .venv/bin/activate

CACHE_DIR=/fs/scratch/PAS3239/group_11/huggingface
export HF_HUB_CACHE="${HF_HUB_CACHE:-$CACHE_DIR/hub}"
export HF_XET_CACHE="${HF_XET_CACHE:-$CACHE_DIR/xet}"
mkdir -p "$HF_HUB_CACHE" "$HF_XET_CACHE"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-$SLURM_CPUS_PER_TASK}"

nvidia-smi
python -m adamoss.benchmark_latency --output-dir "$OUTPUT_DIR" "$@"
