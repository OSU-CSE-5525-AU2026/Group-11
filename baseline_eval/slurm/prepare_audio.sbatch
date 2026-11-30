#!/bin/bash
# Prepare MELD audio on OSC Ascend. Submit from baseline_eval/ (create logs/ first).
#   sbatch slurm/prepare_audio.sbatch
#SBATCH --job-name=adamoss-audio
#SBATCH --account=PAS3239
#SBATCH --clusters=ascend
#SBATCH --partition=nextgen
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail

module load python/3.12
source .venv/bin/activate

python -m adamoss.prepare_audio

python - <<'PY'
from pathlib import Path

from adamoss.data import MELD_DATA_ROOT, load_examples

audio_dir = MELD_DATA_ROOT / "audio"
audio_paths = {example.audio_path(audio_dir) for example in load_examples(Path("data/meld_qa.csv"))}
missing = sorted(path for path in audio_paths if not path.is_file())
if missing:
    raise SystemExit(f"{len(missing)} WAV files missing. First missing file: {missing[0]}")
print(f"Ready: {len(audio_paths)} unique WAV files in {audio_dir}")
PY
