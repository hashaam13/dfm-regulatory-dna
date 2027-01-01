#!/bin/bash
#SBATCH --job-name=promoter_eval
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=promoter_eval_out.txt
#SBATCH --error=promoter_eval_err.txt
set -e
source ~/.bashrc
conda activate flow_matching
# sbatch copies this script to a spool dir, so $0 cannot locate the repo.
REPO="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)}"
cd "$REPO"
[ -d evaluation ] && [ -d sampling ] || { echo "not the repo root: $REPO" >&2; exit 1; }

CKPT=/home/hmuhammad/flow/checkpoints/promoter_masked1_epoch_600.pth
NPY=output_samples/promoter_masked1_ep600.npy

# Generation writes $NPY before any SEI scoring starts. If the job dies during
# scoring, rerun this script: it picks the samples up instead of regenerating.
if [ -f "$NPY" ]; then
  python evaluation/promoter_eval.py \
    --samples "$NPY" --workers 4 \
    --out_csv results/promoter_masked1_ep600.csv
else
  python evaluation/promoter_eval.py \
    --ckpt "$CKPT" --source mask --n_gen 5 --nfe 100 --workers 4 \
    --out_npy "$NPY" \
    --out_csv results/promoter_masked1_ep600.csv
fi
