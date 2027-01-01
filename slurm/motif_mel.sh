#!/bin/bash
#SBATCH --job-name=motif_mel
#SBATCH --cpus-per-task=4
#SBATCH --time=24:00:00
#SBATCH --output=motif_mel_out.txt
#SBATCH --error=motif_mel_err.txt
set -e
source ~/.bashrc
conda activate flow
# sbatch copies this script to a spool dir, so $0 cannot locate the repo.
REPO="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)}"
cd "$REPO"
[ -d evaluation ] && [ -d sampling ] || { echo "not the repo root: $REPO" >&2; exit 1; }
python evaluation/run_seq_analysis.py \
  --dataset "Melanoma Enhancer:data/DeepMEL2_data.pkl:output_samples/mel_uncond_mask_s0.npy" \
  --out_dir results/motif_mel --only motif \
  --motif_db JASPAR2024_CORE_vertebrates_non-redundant_pfms_meme.txt
