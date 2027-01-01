# Discrete flow matching for regulatory DNA

Code and results for *Discrete Flow Matching for Generative Modeling of Regulatory DNA*: DFM applied to
human promoters and to melanoma and fruit-fly brain enhancers, compared with Dirichlet and Fisher flow
matching, with classifier-free guidance for conditional generation.

Trained checkpoints: https://doi.org/10.5281/zenodo.25842317
Promoter data: https://zenodo.org/records/7943307 &nbsp;|&nbsp; Enhancer data: https://zenodo.org/records/10184648

A companion paper benchmarking a parameter-matched LSTM against the same baselines lives at
https://github.com/hashaam13/flow, which shares the data and much of the evaluation code.

## Environment

```bash
conda create -n flow_matching python=3.10 && conda activate flow_matching
pip install -r requirements.txt
```

`requirements.txt` lists the packages the code imports, unpinned: we did not record exact versions at the
time the reported runs were made, so pinning them here would be a guess. The enhancer pipeline, which is
every number in the paper, needs only the core block; the promoter block pulls in a heavy genomics stack
and can be skipped. The `motif` evaluation stage additionally needs `fimo` from the MEME suite, which we
install in a separate environment (`conda activate flow` in `slurm/motif_*.sh`).

## Layout

```
architectures/   network definitions (CNN enhancer model, promoter models) and the conditional transformer
training/        dna_flow.py (enhancers) and promoter_flow.py (promoters)
sampling/        dgm_sample.py (conditional, with guidance), uncond_sample.py, guidance.py
evaluation/      FBD, checkpoint selection, k-mer/GC/motif analysis, manuscript number checking
utils/           shared helpers (dgm_utils, promoter dataset, SEI)
configs/         Hydra configs (dataset, model)
slurm/           the jobs as run on the cluster
figures/         plotting script and the paper figures
results/         every number cited in the paper, as CSV
```

**Run every script from the repository root**, for example `python sampling/dgm_sample.py ...`. Each script
adds the root to `sys.path`, and data and checkpoint paths are relative to the root (`data/`,
`checkpoints/`, `output_samples/`). Data and checkpoints are not in the repo; see the links above.
`evaluation/motif_analysis.py` needs the JASPAR 2024 CORE vertebrate and insect meme files in the root.

## Reproducing the enhancer results

Every number in the DFM paper comes from the commands below. Data, checkpoints and generated samples are
not in the repo; datasets are the Zenodo records cited in the papers.

Throughout, `--stacks` is the **evaluation classifier's** stack count and `--base_stacks` the **generative
model's**. The released melanoma classifier has 4 stacks and 47 classes; the released fly-brain classifier
has 1 stack and 81 classes. Both generative models use 4 stacks (the 5-layer dilated block repeated four
times, hence the 20 convolutional layers described in the paper).

```bash
MELCLF='checkpoints/classifiers/clsMELclean_cnn_dropout02_2023-12-31_12-26-28/epoch=9-step=5540.ckpt'
FBCLF='checkpoints/classifiers/clsDNAclean_cnn_1stack_2023-12-30_15-01-30/epoch=15-step=10480.ckpt'
```

### 1. Train

The recipe below is the corrected one described in the paper: no dropout, peak lr 5e-4 with warmup and
cosine decay, and an exponential moving average of the weights. Earlier checkpoints used dropout 0.3 and a
constant lr of 2e-4 and are not comparable; see the training-recipe section of the paper.

```bash
# conditional, masked source
python training/dna_flow.py dataset=deepmel2 model=cnn source_distribution=mask \
  train.epochs=1000 train.batch_size=256 train.lr=5e-4 model.p_dropout=0.0 \
  train.classifier_free_guidance=true
# unconditional: classifier_free_guidance=false
# uniform source:  source_distribution=uniform
```

Checkpoints are written as `checkpoints/{dataset}_{model}_{source}_{cond|uncond}_epoch_{N}.pth`, with EMA
weights in `model_state_dict` and raw weights in `raw_state_dict`. `train.resume=<ckpt>` restores weights,
optimizer, scaler and epoch. See `slurm/train_*.sh` for the jobs as run.

### 2. Select a checkpoint

Selection is on the **validation** split (`our_rule_valid`) and reporting on the **test** split
(`test_report`), so the two never use the same data. Do not take the minimum of `test_report`.

```bash
python evaluation/ckpt_select.py \
  --ckpt_glob 'checkpoints/deepflybrain_cnn_mask_cond_epoch_*.pth' \
  --epochs 400 600 800 900 1000 --source mask \
  --data_path data/DeepFlyBrain_data.pkl \
  --clf_released "$FBCLF" --clf_validated checkpoints/fb_oracle_val.ckpt \
  --num_classes 81 --hidden 128 --stacks 1 --base_stacks 4 \
  --n_samples 1000 --out_csv results/ckpt_select_mask_cond_fb.csv
```

The checkpoints reported in the paper, all chosen this way:

| model | checkpoint | valid | test |
|---|---|---|---|
| melanoma, conditional, masked | `deepmel2_cnn_mask_cond_epoch_1000.pth` | 4.72 | 5.22 |
| melanoma, conditional, uniform | `deepmel2_cnn_uniform_epoch_900.pth` | 6.50 | 10.03 |
| fly brain, conditional, masked | `deepflybrain_cnn_mask_cond_epoch_900.pth` | 9.18 | 7.84 |
| fly brain, conditional, uniform | `deepflybrain_cnn_uniform_epoch_950.pth` | 11.31 | 8.53 |

### 3. Conditional generation and guidance sweep

```bash
python sampling/dgm_sample.py --mode cfg \
  --base_ckpt checkpoints/deepmel2_cnn_mask_cond_epoch_1000.pth --source mask \
  --num_classes 47 --base_hidden 128 --base_stacks 4 \
  --classes 1 2 3 4 5 --cfg_scales 1 2 3 5 7 --seeds 0 1 2 \
  --n_samples 1000 --nfe 100 --guidance_space logit \
  --out_dir output_samples/guid_mask_mel_ep1000

python evaluation/dgm_eval.py \
  --manifest output_samples/guid_mask_mel_ep1000/manifest.csv \
  --data_path data/DeepMEL2_data.pkl \
  --clfA "$MELCLF" --hiddenA 128 --stacksA 4 --num_classes 47 \
  --real_splits valid test --match_n --floor \
  --out_csv results/mel_mask_ep1000_guidance.csv
```

`--floor` additionally reports the **real-data floor**: the FBD between a class's validation and test
sequences at the same sample size, which is what a perfect generator would score. With `--out_csv` or
`--ref_csv` those floors and the real-sequence class accuracies are written to a `*_reference.csv`.

### 4. Unconditional generation

The unconditional models are reported at the final epoch (1000) with no checkpoint selection. This is
deliberate: taking the last checkpoint blind cannot be accused of tuning on the evaluation metric, and
the margin over the baselines is large enough that selection would not change the conclusion.

```bash
python sampling/uncond_sample.py \
  --ckpt checkpoints/deepmel2_cnn_mask_uncond_epoch_1000.pth \
  --source mask --nfe 100 --n_samples 10000 --seeds 0 1 2 3 4 \
  --hidden 128 --stacks 4 --out_prefix output_samples/mel_uncond_mask

python evaluation/uncond_eval.py \
  --gen output_samples/mel_uncond_mask_s*.npy \
  --data_path data/DeepMEL2_data.pkl --clf "$MELCLF" \
  --hidden 128 --stacks 4 --num_classes 47 \
  --splits train test --n 10000 --out_csv results/mel_uncond_mask.csv
```

Melanoma's test split holds 9,012 sequences, so `--n 10000` evaluates that split at 9,012; fly brain uses
10,000 throughout. FBD is biased upward at small n, so always compare at matched n.

### 5. Sequence-level analysis

```bash
python evaluation/run_seq_analysis.py \
  --dataset "Melanoma Enhancer:data/DeepMEL2_data.pkl:output_samples/mel_uncond_mask_s0.npy" \
  --out_dir results/seq_analysis --only metrics gc_kmer
```

GC-content Wasserstein distance, k-mer Jensen-Shannon divergence and Pearson correlation for k = 1..6,
diversity, uniqueness and memorization. The `motif` stage needs `fimo` from the MEME suite (a separate
conda environment in our setup) and the JASPAR 2024 CORE vertebrate and insect meme files in the
repository root.

### 6. Check the manuscript against the data

```bash
python evaluation/check_paper_numbers.py path/to/manuscript.tex
```

Re-derives every machine-checkable value from `results/*.csv` and verifies it appears in the right table of
the LaTeX source: FBD means and standard deviations, GC and k-mer statistics, motif counts, conditional
class means and per-class bests, the real-data floors, and the checkpoint sweeps. It also checks that a
sample size claimed in a caption is one the table's own data uses, and that a quoted sweep value is the
validation-selected checkpoint rather than the test-split minimum. Exit status 1 on any mismatch. It prints
what it cannot check — the published baselines and the values carried from the earlier manuscript.

## Reproducing the promoter results

Promoters are scored differently from enhancers: the metric is the mean squared error between the
H3K4me3 SEI profile of the generated sequences and that of the held-out test sequences, not FBD.

All nine inputs the promoter dataset needs -- the reference genome and its memmap, the FANTOM TSS table,
the CAGE bigwigs and blacklists, the SEI model and its feature names -- are read from
`data/promoter_design/` relative to the repository root. They are not in the repo; the Zenodo record for
the promoter data is cited in the paper.

```bash
python evaluation/promoter_eval.py \
  --ckpt checkpoints/promoter_masked1_epoch_600.pth \
  --source mask --n_gen 5 --nfe 100 \
  --out_npy output_samples/promoter_masked1_ep600.npy \
  --out_csv results/promoter_masked1_ep600.csv
```

This generates and scores in one pass. Pass `--samples <file.npy>` to score sequences generated earlier
instead.

Checkpoints exist under two different promoter models: those written before December 2026 carry the CNN
of `architectures/promoter_model.py`, later ones the transformer of `architectures/promotor_model_trans.py`.
The file name does not record which. By default `--arch auto` loads the checkpoint into each architecture
in turn under `strict=True` and keeps the one whose keys and shapes match exactly, printing the resolved
architecture and its parameter count before sampling begins. A checkpoint matching neither is an error:
loading it non-strictly would leave layers at their initialisation and still produce sequences.

## FBD

`utils/dgm_utils.py` provides two estimators. `fbd_fixed` computes Tr sqrt(S1 S2) as the sum of
square-rooted eigenvalues of S1^(1/2) S2 S1^(1/2) in float64, which is the same quantity as
`scipy.linalg.sqrtm(S1 @ S2)` used by Stark et al. and is the numerically stable form. **Use this one**; all
published values are comparable with it. `fbd_legacy` symmetrises `S1 @ S2` before the eigendecomposition,
which changes the eigenvalues and biases FBD upward. It is retained only to reproduce our earlier tables.

Embeddings are the 128-dimensional output of the first linear layer of the classifier head, after mean
pooling over sequence positions, matching the reference implementation exactly.

## Classifier-free guidance

`sampling/guidance.py` implements guidance for the mixture path. The default and the method reported in the
paper is `--guidance_space logit`: the conditional and unconditional logits are extrapolated before the
softmax, so guidance reweights which token a jump selects and leaves the jump timing, set by the
scheduler's exit rate, unchanged.

`--guidance_space prob` is an implemented alternative that mixes the two softmax outputs directly,
`p_u + gamma (p_c - p_u)`, repaired with `--repair clamp|project` when the result leaves the simplex, and
`--guidance_space geom` takes the geometric mean. Neither beats logit space at its best operating point and
neither is reported in the paper; the probability-space rows are the `cfgp*` entries in the guidance CSVs.

## Checkpoints

Model checkpoints are archived at **https://doi.org/10.5281/zenodo.25842317**: the four conditional models
(melanoma and fly brain, masked and uniform source), the four unconditional models, and the validated fly
brain evaluation classifier. Optimizer state has been stripped; the EMA weights are in `model_state_dict`
and each file carries the Hydra config that produced it under `config`.

The released melanoma and fly brain evaluation classifiers are not redistributed here -- they are from
Stark et al. and come with the Dirichlet Flow Matching release.
