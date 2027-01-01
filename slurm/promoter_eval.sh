#!/bin/bash
#SBATCH --job-name=promoter_eval
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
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

# sbatch slurm/promoter_eval.sh /path/to/checkpoint.pth [valid|test]
# Select among candidate epochs on valid, then report the winner on test.
CKPT="${1:-/home/hmuhammad/flow/checkpoints/promoter_masked1_epoch_600.pth}"
SPLIT="${2:-test}"
TAG=$(basename "$CKPT" .pth)_${SPLIT}
NPY="output_samples/${TAG}.npy"
CSV="results/${TAG}.csv"
echo "split:      $SPLIT"
echo "checkpoint: $CKPT"
echo "samples:    $NPY"
echo "results:    $CSV"

# Generation writes $NPY before any SEI scoring starts. If the job dies during
# scoring, resubmit with the same checkpoint: it picks the samples up instead
# of regenerating them.
if [ -f "$NPY" ]; then
  echo "samples already present, scoring only"
  python evaluation/promoter_eval.py --samples "$NPY" --split "$SPLIT" --workers 4 --out_csv "$CSV"
else
  python evaluation/promoter_eval.py \
    --ckpt "$CKPT" --split "$SPLIT" --source mask --n_gen 5 --nfe 100 --workers 4 \
    --out_npy "$NPY" --out_csv "$CSV"
fi
