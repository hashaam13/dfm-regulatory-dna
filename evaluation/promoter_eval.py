"""Generate promoter sequences from a DFM checkpoint and score them with SEI.

Replaces the two hard-coded scripts this work used to be split across: generation
wrote a fixed .npy, scoring read that fixed name back. Both the checkpoint and the
architecture are arguments here, because checkpoints exist under two different
promoter models (see --arch).

The reported number is the mean squared error between the H3K4me3 SEI profile of
the generated sequences and that of the held-out test sequences, averaged over
independent generations, with the standard error over those generations.

    python evaluation/promoter_eval.py \
        --ckpt checkpoints/promoter_masked1_epoch_600.pth \
        --source mask --n_gen 5 --nfe 100 \
        --out_npy output_samples/promoter_masked1_ep600.npy \
        --out_csv results/promoter_masked1_ep600.csv

Pass --samples to skip generation and score an existing .npy of shape
(n_gen, n_seqs, 1024).
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import argparse
import csv
import os

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from selene_sdk.utils import NonStrandSpecific

from flow_matching.path import MixtureDiscreteProbPath
from flow_matching.path.scheduler import PolynomialConvexScheduler
from flow_matching.solver import MixtureDiscreteEulerSolver
from flow_matching.utils import ModelWrapper

from utils.promoter_dataset import PromoterDataset
from utils.sei import Sei
from utils.esm import upgrade_state_dict

SEQ_LEN = 1024
N_SEI_FEATURES = 21907


class MaskedWrappedModel(ModelWrapper):
    """Suppresses the mask token in the sampled distribution."""

    def __init__(self, model, mask_token):
        super().__init__(model)
        self.mask_token = mask_token

    def forward(self, x, t, **extras):
        with torch.no_grad():
            logits = self.model(x=x, t=t, signal=extras["label"]).float()
            if self.mask_token is not None:
                logits[..., self.mask_token] = -1e9
            return torch.softmax(logits, dim=-1)


def build_model(arch, vocab_size, device):
    if arch == "cnn":
        from architectures.promoter_model import PromoterModel
    elif arch == "transformer":
        from architectures.promotor_model_trans import PromoterModel
    else:
        raise ValueError(arch)
    return PromoterModel(vocab_size=vocab_size).to(device)


def load_denoiser(ckpt_path, arch, vocab_size, device):
    """Load the checkpoint, resolving the architecture against its own weights.

    Checkpoints written before the promoter model was changed carry CNN weights;
    later ones carry transformer weights. The file name does not record which, so
    with --arch auto we try both and keep the one whose keys and shapes match
    exactly. A checkpoint that matches neither is an error, not a warning: loading
    it non-strictly would silently leave layers at their initialisation.
    """
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    state = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt

    candidates = [arch] if arch != "auto" else ["cnn", "transformer"]
    errors = {}
    for cand in candidates:
        model = build_model(cand, vocab_size, device)
        try:
            model.load_state_dict(state, strict=True)
        except RuntimeError as exc:
            errors[cand] = str(exc).splitlines()[0]
            continue
        n_par = sum(p.numel() for p in model.parameters())
        print(f"architecture: {cand}  ({n_par:,} parameters)")
        if "epoch" in ckpt:
            print(f"checkpoint epoch: {ckpt['epoch']}")
        model.eval()
        return model, cand

    msg = "\n".join(f"  {k}: {v}" for k, v in errors.items())
    raise SystemExit(
        f"{ckpt_path} does not load cleanly into any known promoter model:\n{msg}"
    )


def load_sei(sei_model, sei_names, device):
    seifeatures = pd.read_csv(sei_names, sep="|", header=None)
    sei = NonStrandSpecific(Sei(4096, N_SEI_FEATURES))
    sei.load_state_dict(
        upgrade_state_dict(
            torch.load(sei_model, map_location=device, weights_only=False)["state_dict"],
            prefixes=["module."],
        )
    )
    sei.to(device)
    sei.eval()
    return sei, seifeatures


def sei_profile(seq_one_hot, sei, device):
    """SEI output for one batch of one-hot sequences, padded to 4096 as SEI expects."""
    B = seq_one_hot.shape[0]
    sei_inp = torch.cat(
        [
            torch.ones((B, 4, 1536), device=device) * 0.25,
            seq_one_hot.transpose(1, 2),
            torch.ones((B, 4, 1536), device=device) * 0.25,
        ],
        dim=2,
    ).float()
    with torch.no_grad():
        return sei(sei_inp).cpu().detach().numpy()


def generate(model, loader, args, device):
    scheduler = PolynomialConvexScheduler(n=2.0)
    path = MixtureDiscreteProbPath(scheduler=scheduler)
    vocab = 4 + (1 if args.source == "mask" else 0)
    mask_token = 4 if args.source == "mask" else None
    solver = MixtureDiscreteEulerSolver(
        model=MaskedWrappedModel(model, mask_token), path=path, vocabulary_size=vocab
    )

    out = []
    for i, batch in enumerate(loader):
        signal = batch[:, :, 4:5].to(device)
        per_batch = []
        for g in range(args.n_gen):
            torch.manual_seed(args.seed + g)
            if args.source == "mask":
                x_init = (
                    torch.zeros(size=(batch.shape[0], SEQ_LEN), device=device) + mask_token
                ).long()
            else:
                x_init = torch.randint(
                    size=(batch.shape[0], SEQ_LEN), high=vocab, device=device
                )
            sol = solver.sample(
                x_init=x_init,
                step_size=1.0 / args.nfe,
                verbose=False,
                return_intermediates=False,
                time_grid=torch.tensor([0.0, 1.0 - args.epsilon]),
                label=signal,
            )
            per_batch.append(sol.cpu().detach().numpy())
        out.append(np.stack(per_batch, axis=0))
        print(f"  batch {i + 1}: {out[-1].shape[1]} sequences x {args.n_gen} generations")
    return np.concatenate(out, axis=1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt")
    p.add_argument("--arch", default="auto", choices=["auto", "cnn", "transformer"],
                   help="auto resolves the architecture against the checkpoint's own weights")
    p.add_argument("--source", default="mask", choices=["mask", "uniform"])
    p.add_argument("--n_gen", type=int, default=5, help="independent generations")
    p.add_argument("--nfe", type=int, default=100)
    p.add_argument("--epsilon", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch_size", type=int, default=1024)
    p.add_argument("--sei_batch", type=int, default=128)
    p.add_argument("--workers", type=int, default=4,
                   help="DataLoader workers; match --cpus-per-task under SLURM")
    p.add_argument("--sei_model", default="data/promoter_design/best.sei.model.pth.tar")
    p.add_argument("--sei_names", default="data/promoter_design/target.sei.names")
    p.add_argument("--split", default="test", choices=["valid", "test"],
                   help="select candidate checkpoints on valid; report the winner on test")
    p.add_argument("--samples", help="score this .npy instead of generating")
    p.add_argument("--out_npy")
    p.add_argument("--out_npz", help="per-sequence arrays the figure script needs")
    p.add_argument("--out_csv")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    test_ds = PromoterDataset(split=args.split, n_tsses=100000, rand_offset=0)
    print(f"split: {args.split}")
    loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.workers, pin_memory=True)

    if args.samples:
        samples = np.load(args.samples)
        arch = "n/a (scored from file)"
        print(f"scoring {args.samples} {samples.shape}")
    else:
        if not args.ckpt:
            raise SystemExit("give --ckpt to generate, or --samples to score an existing file")
        model, arch = load_denoiser(args.ckpt, args.arch, 4 + (1 if args.source == "mask" else 0), device)
        samples = generate(model, loader, args, device)
        print(f"generated {samples.shape}")
        if args.out_npy:
            os.makedirs(os.path.dirname(args.out_npy) or ".", exist_ok=True)
            np.save(args.out_npy, samples)
            print(f"wrote {args.out_npy}")

    n_gen, n_seqs, _ = samples.shape

    # The denoiser is finished with; SEI is large and wants the room.
    model = None
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    sei, seifeatures = load_sei(args.sei_model, args.sei_names, device)
    h3k4 = seifeatures[1].str.strip().values == "H3K4me3"

    # Only the per-sequence mean over H3K4me3 features is ever used, so reduce
    # each batch as it is scored. Keeping every feature would hold
    # (n_gen + 1) x n_seqs x 21907 floats -- over 7 GB at n_gen=5 -- to compute
    # 0.3 MB of means, and the job is killed on any node without that headroom.
    gen_h3k4 = np.zeros((n_gen, n_seqs))
    test_h3k4 = np.zeros(n_seqs)
    # Kept for the figures: GC fraction, base composition and the target
    # expression each sequence was conditioned on. Accumulated here because this
    # is the only pass that holds both the samples and the real sequences.
    gen_gc = np.zeros((n_gen, n_seqs))
    test_gc = np.zeros(n_seqs)
    gen_bp = np.zeros((SEQ_LEN, 4))
    test_bp = np.zeros((SEQ_LEN, 4))
    target_exp = np.zeros(n_seqs)
    with torch.no_grad():
        for g in range(n_gen):
            for i in range(0, n_seqs, args.sei_batch):
                chunk = torch.as_tensor(samples[g, i:i + args.sei_batch],
                                        dtype=torch.long, device=device)
                one_hot = torch.nn.functional.one_hot(chunk, num_classes=5).float()[:, :, :4]
                prof = sei_profile(one_hot, sei, device)
                gen_h3k4[g, i:i + args.sei_batch] = prof[:, h3k4].mean(axis=1)
                oh = one_hot.cpu().numpy()
                gen_gc[g, i:i + args.sei_batch] = oh[:, :, 1:3].sum(axis=(1, 2)) / SEQ_LEN
                gen_bp += oh.sum(axis=0) / (n_gen * n_seqs)
            print(f"  scored generation {g + 1}/{n_gen}")
        # A separate loader: --batch_size sizes generation, which SEI cannot take.
        # SEI sees 4096-long inputs, so 1024 of them is a single 3.75 GiB allocation.
        sei_loader = DataLoader(test_ds, batch_size=args.sei_batch, shuffle=False,
                                num_workers=args.workers, pin_memory=True)
        off = 0
        for batch in sei_loader:
            prof = sei_profile(batch[:, :, :4].to(device), sei, device)
            n = prof.shape[0]
            test_h3k4[off:off + n] = prof[:, h3k4].mean(axis=1)
            b = batch.numpy()
            test_gc[off:off + n] = b[:, :, 1:3].sum(axis=(1, 2)) / SEQ_LEN
            test_bp += b[:, :, :4].sum(axis=0) / n_seqs
            # Signal track, trimmed as in the original analysis, back from log10.
            target_exp[off:off + n] = (10 ** b[:, 12:-12, 4] - 1).sum(axis=-1)
            off += n
        print(f"  scored {off} test sequences")

    per_gen = [float(((gen_h3k4[g] - test_h3k4) ** 2).mean()) for g in range(n_gen)]
    mean_mse = float(np.mean(per_gen))
    # Both are reported: the manuscript's promoter table quotes the standard
    # deviation over generations, which is sqrt(n_gen) times the standard error.
    sd = float(np.std(per_gen, ddof=1)) if n_gen > 1 else float("nan")
    stderr = sd / np.sqrt(n_gen) if n_gen > 1 else float("nan")

    for g, v in enumerate(per_gen):
        print(f"generation {g}: MSE {v:.4f}")
    print(f"\nMean MSE: {mean_mse:.6f}  SD: {sd:.6f}  StdErr: {stderr:.6f}"
          f"  (n_gen={n_gen}, n_seqs={n_seqs})")
    print(f"as the manuscript table prints it: {mean_mse:.3f} +/- {sd:.3f}")

    if args.out_npz:
        os.makedirs(os.path.dirname(args.out_npz) or ".", exist_ok=True)
        np.savez_compressed(args.out_npz, gen_h3k4=gen_h3k4, test_h3k4=test_h3k4,
                            gen_gc=gen_gc, test_gc=test_gc, gen_bp=gen_bp,
                            test_bp=test_bp, target_exp=target_exp,
                            split=args.split, ckpt=str(args.ckpt or args.samples))
        print(f"wrote {args.out_npz}")

    if args.out_csv:
        os.makedirs(os.path.dirname(args.out_csv) or ".", exist_ok=True)
        with open(args.out_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["ckpt", "arch", "split", "source", "nfe", "generation", "mse",
                        "mean_mse", "sd_mse", "stderr_mse", "n_gen", "n_seqs"])
            for g, v in enumerate(per_gen):
                w.writerow([args.ckpt or args.samples, arch, args.split, args.source,
                            args.nfe, g, f"{v:.6f}", f"{mean_mse:.6f}", f"{sd:.6f}",
                            f"{stderr:.6f}", n_gen, n_seqs])
        print(f"wrote {args.out_csv}")


if __name__ == "__main__":
    main()
