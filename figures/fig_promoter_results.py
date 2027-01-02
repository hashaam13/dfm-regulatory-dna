"""The four promoter figures, rebuilt from one .npz written by promoter_eval.py.

Everything plotted here is read from that file. Nothing is hardcoded, so the
correlation printed on the scatter is computed from the same arrays that produced
the MSE in the results CSV rather than carried over from an earlier analysis.

    python evaluation/promoter_eval.py \
        --samples output_samples/promoter_masked_epoch_500_test.npy \
        --out_npz results/promoter_masked_epoch_500_test.npz \
        --out_csv results/promoter_masked_epoch_500_test.csv

    python figures/fig_promoter_results.py \
        --npz results/promoter_masked_epoch_500_test.npz --out_dir figures/final

Produces correlation.pdf, box_plot.pdf, promoter_activity_histogram.pdf and
gc_content.pdf, the four the manuscript includes, plus base_composition.pdf.
"""
import argparse
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Mean SEI H3K4me3 prediction over the genomic background, used by the original
# analysis to express activity as fold above baseline. Changing it rescales the
# activity axes and nothing else.
GENOMIC_BASELINE = 0.004138


def fig_correlation(d, out):
    """Designed vs human activity, averaged over generations, as in the manuscript."""
    x = d["gen_h3k4"].mean(axis=0)
    y = d["test_h3k4"]
    r = float(np.corrcoef(x, y)[0, 1])

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(x, y, s=15, alpha=0.6, edgecolors="black", linewidth=0.3, c="#2E86AB")
    lims = [min(x.min(), y.min()), max(x.max(), y.max())]
    ax.plot(lims, lims, "k--", alpha=0.5, linewidth=1, label="y = x")
    ax.set_xlabel("Designed sequences\ntranscriptional activity prediction",
                  fontsize=10, labelpad=10)
    ax.set_ylabel("Human sequences\ntranscriptional activity prediction",
                  fontsize=10, labelpad=10)
    ax.text(0.05, 0.95, f"r = {r:.3f}", transform=ax.transAxes, fontsize=10,
            verticalalignment="top",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8,
                      edgecolor="gray"))
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(True, alpha=0.1, linestyle="--")
    fig.tight_layout()
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return r


def fig_boxplot(d, out):
    """Activity by decile of the expression each sequence was conditioned on."""
    exp = np.log10(1 + d["target_exp"])
    gen = d["gen_h3k4"][0] / GENOMIC_BASELINE
    real = d["test_h3k4"] / GENOMIC_BASELINE

    edges = np.quantile(exp, np.linspace(0, 1, 11))
    edges[-1] += 1e-9
    idx = np.clip(np.digitize(exp, edges[1:-1]), 0, 9)
    labels = [f"{i * 10}-{(i + 1) * 10}%" for i in range(10)]

    fig, ax = plt.subplots(figsize=(10, 5))
    w = 0.38
    for k, (vals, colour, name) in enumerate(
            [(real, "gray", "Human genome sequence"),
             (gen, "#c0392b", "Designed sequence")]):
        data = [vals[idx == i] for i in range(10)]
        pos = np.arange(10) + (k - 0.5) * w
        bp = ax.boxplot(data, positions=pos, widths=w * 0.9, showfliers=False,
                        patch_artist=True, medianprops=dict(color="black"))
        for box in bp["boxes"]:
            box.set_facecolor(colour)
        ax.plot([], [], color=colour, linewidth=8, label=name)

    ax.set_xticks(np.arange(10))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=9)
    ax.set_xlabel("Targeted promoter transcriptional activity for sequence "
                  "generation (percentile)", fontsize=10)
    ax.set_ylabel("Sequence promoter activity prediction\n(fold above baseline)",
                  fontsize=10)
    ax.legend(frameon=False, fontsize=10)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_activity_hist(d, out):
    real = d["test_h3k4"]
    gen = d["gen_h3k4"][0]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(real, bins=50, alpha=0.7, label="Human promoters",
            color="#2E86AB", edgecolor="black", linewidth=0.5)
    ax.hist(gen, bins=50, alpha=0.7, label="Designed promoters",
            color="#E8A33D", edgecolor="black", linewidth=0.5)
    ax.axvline(GENOMIC_BASELINE, color="red", linestyle="--", linewidth=2,
               label=f"Genomic baseline ({GENOMIC_BASELINE:.4f})")
    ax.set_xlabel("Predicted activity", fontsize=11)
    ax.set_ylabel("Frequency", fontsize=11)
    ax.legend(fontsize=10, frameon=False)
    ax.grid(True, alpha=0.2, linestyle="--")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_gc(d, out):
    from scipy.stats import gaussian_kde, ks_2samp
    real, gen = d["test_gc"], d["gen_gc"][0]
    x = np.linspace(0, 1, 500)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for vals, style, name in [(real, "-", "Real sequences"),
                              (gen, "--", "Generated sequences")]:
        k = gaussian_kde(vals)(x)
        ax.plot(x, k, linewidth=3, linestyle=style, label=name)
        ax.fill_between(x, k, alpha=0.2)
    ax.set_xlabel("GC content", fontsize=11)
    ax.set_ylabel("Density", fontsize=11)
    ax.legend(frameon=False)
    ax.grid(alpha=0.2)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    ks = ks_2samp(real, gen)
    return real.mean(), gen.mean(), ks.statistic, ks.pvalue


def fig_base_composition(d, out):
    pos = np.arange(d["test_bp"].shape[0]) - 512
    fig, axes = plt.subplots(2, 1, figsize=(10, 5), sharex=True, sharey=True)
    for ax, key, title in [(axes[0], "gen_bp", "Designed promoter sequences"),
                           (axes[1], "test_bp", "Human genome promoter sequences")]:
        for j, base in enumerate("ACGT"):
            ax.plot(pos, d[key][:, j], linewidth=1, label=base)
        ax.set_title(title, fontsize=10)
        ax.set_ylabel("Proportion", fontsize=10)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].legend(ncol=4, frameon=False, fontsize=9)
    axes[1].set_xlabel("Relative position (basepair)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--npz", required=True)
    p.add_argument("--out_dir", default="figures/final")
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    d = np.load(args.npz, allow_pickle=True)

    n_gen, n_seqs = d["gen_h3k4"].shape
    print(f"{args.npz}: {n_gen} generations x {n_seqs} sequences, "
          f"split {d['split']}, checkpoint {d['ckpt']}")

    r = fig_correlation(d, os.path.join(args.out_dir, "correlation.pdf"))
    fig_boxplot(d, os.path.join(args.out_dir, "box_plot.pdf"))
    fig_activity_hist(d, os.path.join(args.out_dir, "promoter_activity_histogram.pdf"))
    gc_real, gc_gen, ks_d, ks_p = fig_gc(d, os.path.join(args.out_dir, "gc_content.pdf"))
    fig_base_composition(d, os.path.join(args.out_dir, "base_composition.pdf"))

    # Values the manuscript quotes in prose, so they are printed to be checked.
    print(f"\ncorrelation, designed vs human (mean over generations) : r = {r:.4f}")
    print(f"  manuscript sec. Fig. correlation states 0.751")
    print(f"correlation, single generation                         : "
          f"r = {np.corrcoef(d['gen_h3k4'][0], d['test_h3k4'])[0, 1]:.4f}")
    print(f"GC mean, real {gc_real:.4f}  generated {gc_gen:.4f}  "
          f"(KS D = {ks_d:.4f}, p = {ks_p:.3g})")
    print(f"\nwrote 5 figures to {args.out_dir}/")


if __name__ == "__main__":
    main()
