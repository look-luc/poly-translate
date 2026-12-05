#!/bin/bash
#SBATCH --partition=aa100
#SBATCH --qos=gpu-long
#SBATCH --gres=gpu:a100_80gb:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80640M
#SBATCH --time=7-00:00:00
#SBATCH --output=/projects/%u/poly-translate/logs/%j.log
#SBATCH --job-name=multimodal-multiling-translate
#SBATCH --account=ucb-general
#SBATCH --mail-type=END,FAIL

mkdir -p "/projects/$USER/poly-translate/logs"

SLURM_TMPDIR="${SLURM_SCRATCH:-/tmp/$USER/scratch}"
export HF_HOME="/scratch/alpine/$USER/.cache/huggingface"
export CUDA_LAUNCH_BLOCKING=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$HF_HOME"

export LOCAL_OUTPUT_DIR="$SLURM_TMPDIR/outputs"

cd ..
module load uv
module load python
uv sync
uv run run.py "$1" "$1"
