#!/bin/bash
#SBATCH --partition=artxpro6000
#SBATCH --qos=gpu-normal
#SBATCH --gres=gpu:rtx_pro_6000_2g.48gb:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80640M
#SBATCH --time=24:00:00
#SBATCH --output=/projects/%u/poly-translate/logs/%j.log
#SBATCH --job-name=multimodal-multiling-translate
#SBATCH --account=ucb-general
#SBATCH --mail-type=END,FAIL

mkdir -p "/projects/$USER/poly-translate/logs"

SLURM_TMPDIR="${SLURM_SCRATCH:-/tmp/$USER/scratch}"
export HF_HOME="/scratch/alpine/$USER/.cache/huggingface"
export HF_HOME=/scratch/alpine/$USER/hf_cache
export HF_DATASETS_CACHE=/scratch/alpine/$USER/hf_cache/datasets
export CUDA_LAUNCH_BLOCKING=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$HF_HOME"

export LOCAL_OUTPUT_DIR="$SLURM_TMPDIR/outputs"

set -a
source .env
set +a

# export HF_TOKEN="${HF_TOKEN:-${HUGGINGFACE_TOKEN:-${HF_KEY:-}}}"
# export HUGGINGFACE_TOKEN="${HUGGINGFACE_TOKEN:-$HF_TOKEN}"

module load uv
module load python
uv pip install torchcodec
uv sync --locked
if [ -n "$HF_TOKEN_VAL" ]; then
    uv run python -c "import os; from huggingface_hub import login; login(token=os.environ['HF_KEY'])"
fi
uv run run.py "$1" "$1"
