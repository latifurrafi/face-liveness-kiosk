"""Plots for the report and slides, drawn from the saved scores."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.common import RESULTS, ROOT
from src.eval_pad import fuse
from src.pad import FUSION_FILE

BLUE, ORANGE, GREY, INK = "#0072B2", "#D55E00", "#8a8a8a", "#222222"  # Okabe and Ito, safe for colour-blind readers
PAPER = ROOT / "paper" / "figures"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral"], "mathtext.fontset": "stix", "font.size": 8, "pdf.fonttype": 42, "axes.linewidth": .6, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GREY,
                     "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK, "ytick.color": INK, "savefig.dpi": 400})


def save(fig, name):
    fig.savefig(RESULTS / f"{name}.png", bbox_inches="tight")
    if PAPER.is_dir():  # vector version for the LaTeX paper
        fig.savefig(PAPER / f"{name}.pdf", bbox_inches="tight", pad_inches=.01)
    plt.close(fig)


def formats():
    """Accepted attacks per type, split by image format."""
    d = json.loads((RESULTS / "errors.json").read_text())["celeba"]["per_type"]
    names = sorted(d, key=lambda k: -d[k]["accepted_rare"] / max(1, d[k]["n_rare"]))
    fig, ax = plt.subplots(figsize=(3.45, 2.95)); y = np.arange(len(names))
    for off, key, colour, label in ((-.2, "rare", ORANGE, "640 × 480 images"), (.2, "other", BLUE, "All other formats")):
        for i, k in enumerate(names):
            n, hit = d[k][f"n_{key}"], d[k][f"accepted_{key}"]
            v = 100 * hit / n if n else 0
            ax.barh(i + off, v, .37, color=colour, label=label if i == 0 else None)
            ax.text(v + .9, i + off, f"{hit}/{n}" if n else "none tested", va="center", fontsize=6.6, color=INK, bbox=dict(fc="white", ec="none", pad=.4))
    ax.axvline(5, color=INK, lw=.8, ls="--", label="Limit, 5%", zorder=0)
    ax.set_yticks(y, names); ax.invert_yaxis(); ax.set(xlim=(0, 76), xlabel="APCER (%)"); ax.tick_params(axis="y", length=0)
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")
    save(fig, "pad_formats")


def lfw():
    d, s = json.loads((RESULTS / "lfw.json").read_text()), np.load(RESULTS / "lfw_scores.npz")
    fig, ax = plt.subplots(figsize=(3.45, 1.95))
    bins = np.linspace(-.25, 1, 80)
    for m, colour, label in ((~s["same"], ORANGE, "Impostor pairs"), (s["same"], BLUE, "Genuine pairs")):
        ax.hist(s["scores"][m], bins, density=True, color=colour, alpha=.35); ax.hist(s["scores"][m], bins, density=True, histtype="step", color=colour, lw=1, label=label)
    ax.axvline(d["verification"]["arcface_aligned"]["threshold"], color=INK, lw=.9, ls="--", label="Mean threshold")
    ax.set(xlabel="Cosine similarity", ylabel="Density", xlim=(-.25, 1)); ax.legend(frameon=False, fontsize=7.5)
    save(fig, "lfw_scores")


def pad():
    """Score distributions on both datasets, and detection error trade-off (DET) curves on normal-deviate axes."""
    from scipy.stats import norm
    fusion = json.loads(FUSION_FILE.read_text())
    a, b = np.load(RESULTS / "pad_celeba_scores.npz"), np.load(RESULTS / "pad_lcc_scores.npz")
    sets = [("(a) CelebA-Spoof", fuse(a, fusion), a["kind"] == 0), ("(b) LCC-FASD, unseen", fuse(b, fusion), b["live"])]
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.2), width_ratios=(1, 1, 1.05))
    for ax, (title, score, live) in zip(axes, sets):
        bins = np.linspace(0, 1, 41)
        for m, colour, label in ((~live, ORANGE, "Attack"), (live, BLUE, "Live")):
            share = np.full(m.sum(), 100 / m.sum())
            ax.hist(score[m], bins, weights=share, color=colour, alpha=.3); ax.hist(score[m], bins, weights=share, histtype="step", color=colour, lw=1, label=label)
        ax.axvline(fusion["threshold"], color=INK, lw=.9, ls="--", label="Threshold $t^*$")
        ax.set_yscale("log"); ax.set(ylim=(.03, 150), xlim=(0, 1), xlabel="Liveness score $P$", title=title); ax.set_yticks([.1, 1, 10, 100], ["0.1", "1", "10", "100"]); ax.minorticks_off()
    axes[0].set_ylabel("Share of images (%)"); axes[0].legend(frameon=False, fontsize=7.5, loc="upper center")
    ax, ticks = axes[2], np.array([1, 2, 5, 10, 20, 40])
    ax.add_patch(plt.Rectangle((-4, -4), 4 + norm.ppf(.05), 4 + norm.ppf(.05), fc="#e4e4e4", ec="none", zorder=0)); ax.text(norm.ppf(.0068), norm.ppf(.0078), "A3 target", fontsize=7)
    line = np.linspace(-4, 1); ax.plot(line, line, color=GREY, lw=.6, ls=":")
    for (_, score, live), colour, name, mark in zip(sets, (INK, ORANGE), ("CelebA-Spoof", "LCC-FASD"), ("o", "s")):
        cuts = np.unique(score)
        fa, fr = 1 - np.searchsorted(np.sort(score[~live]), cuts) / (~live).sum(), np.searchsorted(np.sort(score[live]), cuts) / live.sum()
        ok = (fa > .002) & (fr > .002) & (fa < .7) & (fr < .7)
        ax.plot(norm.ppf(fa[ok]), norm.ppf(fr[ok]), color=colour, lw=1.1, label=name)
        ax.plot(norm.ppf((score[~live] >= fusion["threshold"]).mean()), norm.ppf((score[live] < fusion["threshold"]).mean()), mark, ms=4.5, color=colour, mec="white", mew=.6)
    ax.set_xticks(norm.ppf(ticks / 100), ticks); ax.set_yticks(norm.ppf(ticks / 100), ticks)
    ax.set(xlim=norm.ppf((.006, .45)), ylim=norm.ppf((.006, .45)), xlabel="APCER (%)", ylabel="BPCER (%)", title="(c) DET curves"); ax.grid(color="#dddddd", lw=.4); ax.set_axisbelow(True)
    ax.text(norm.ppf(.095), norm.ppf(.031), "CelebA-Spoof", fontsize=7.5); ax.text(norm.ppf(.25), norm.ppf(.172), "LCC-FASD", fontsize=7.5, color=ORANGE)
    for ax in axes:
        ax.title.set_size(8.5)
    fig.tight_layout(w_pad=1.2); save(fig, "pad_scores")


if __name__ == "__main__":
    lfw(), pad(), formats()
