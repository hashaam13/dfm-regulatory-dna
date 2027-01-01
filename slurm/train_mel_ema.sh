#!/bin/bash
#SBATCH --job-name=mel_ema
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --output=train_mel_ema_out.txt
#SBATCH --error=train_mel_ema_err.txt
set -e
source ~/.bashrc
conda activate flow_matching
# sbatch copies this script to a spool dir, so $0 cannot locate the repo.
REPO="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)}"
cd "$REPO"
[ -d evaluation ] && [ -d sampling ] || { echo "not the repo root: $REPO" >&2; exit 1; }
python training/dna_flow.py dataset=deepmel2 model=cnn train.epochs=1000 source_distribution=uniform
