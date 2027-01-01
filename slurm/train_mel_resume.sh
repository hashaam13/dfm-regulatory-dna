#!/bin/bash
#SBATCH --job-name=mel_resume
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --output=train_mel_resume_out.txt
#SBATCH --error=train_mel_resume_err.txt
set -e
source ~/.bashrc
conda activate flow_matching
# sbatch copies this script to a spool dir, so $0 cannot locate the repo.
REPO="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)}"
cd "$REPO"
[ -d evaluation ] && [ -d sampling ] || { echo "not the repo root: $REPO" >&2; exit 1; }
cp checkpoints/melcond_transformer_latest.pth checkpoints/resume_ep606.pth
python training/dna_flow.py dataset=deepmel2 model=cnn train.epochs=1000 source_distribution=uniform \
  train.resume=checkpoints/resume_ep606.pth
