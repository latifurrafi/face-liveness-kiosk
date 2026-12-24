"""Plots for the report and slides, drawn from the saved scores."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

from src.common import RESULTS, ROOT
from src.eval_pad import fuse
from src.pad import FUSION_FILE

BLUE, ORANGE, GREY, INK = "#2a6fbb", "#d9641e", "#8a95a3", "#1d2733"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GREY,
                     "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK, "ytick.color": INK, "savefig.dpi": 300})


def save(fig, name):
    fig.savefig(RESULTS / f"{name}.png", bbox_inches="tight")
    plt.close(fig)


def pipeline():
    """Vertical flow for one column of the report. Blue steps were trained in this project."""
    fig, ax = plt.subplots(figsize=(3.4, 3.2))

    def box(x, y, w, h, text, hot=False, size=7.2):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=.08", fc=BLUE if hot else "#e9edf2", ec="none"))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color="white" if hot else INK)

    def arrow(x0, y0, x1, y1):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1, shrinkA=0, shrinkB=0, mutation_scale=8))

    left, wide, side = .5, 5.0, 6.0
    box(left, 6.2, wide, .55, "Webcam frame or picture"); arrow(3, 6.2, 3, 5.95)
    box(left, 5.4, wide, .55, "YuNet: face box and five landmarks")
    for x, text in ((0, "Face CNN\n1.4 × box"), (1.55, "Wide CNN\n2.1 × box"), (3.1, "LBP colour\nSVM"), (4.65, "FFT\nSVM")):
        arrow(3, 5.4, x + .675, 4.98); box(x, 4.2, 1.35, .75, text, True, 6.3); arrow(x + .675, 4.2, 3, 3.88)
    box(left, 3.3, wide, .55, "Score fusion: is the face live?", True)
    arrow(5.5, 3.575, side, 3.575); box(side, 3.3, 1.05, .55, "Spoof", size=6)
    arrow(3, 3.3, 3, 3.05); ax.text(3.2, 3.175, "if live", fontsize=6.3, va="center")
    box(left, 2.5, wide, .55, "Alignment, ArcFace embedding"); arrow(3, 2.5, 3, 2.25)
    box(left, 1.7, wide, .55, "Cosine match with enrolled people")
    arrow(5.5, 1.975, side, 1.975); box(side, 1.7, 1.05, .55, "Unknown", size=6)
    arrow(3, 1.7, 3, 1.45); box(left, .9, wide, .55, "Attendance log: ID, time, scores")
    ax.set(xlim=(-.02, 7.1), ylim=(.85, 6.8)); ax.axis("off")
    fig.savefig(ROOT / "report" / "pipeline.png", bbox_inches="tight", dpi=300); plt.close(fig)


def formats():
    """Accepted spoofs per attack type, split by picture format."""
    d = json.loads((RESULTS / "errors.json").read_text())["celeba"]["per_type"]
    names = sorted(d, key=lambda k: -d[k]["accepted_rare"] / max(1, d[k]["n_rare"]))
    fig, ax = plt.subplots(figsize=(3.4, 2.95)); y = np.arange(len(names))
    for off, key, colour, label in ((-.2, "rare", ORANGE, "640 × 480 pictures"), (.2, "other", BLUE, "Other formats")):
        for i, k in enumerate(names):
            n, hit = d[k][f"n_{key}"], d[k][f"accepted_{key}"]
            v = 100 * hit / n if n else 0
            ax.barh(i + off, v, .36, color=colour, label=label if i == 0 else None)
            ax.text(v + 1, i + off, f"{hit}/{n}" if n else "no pictures", va="center", fontsize=5.8, color=INK)
    ax.set_yticks(y, names, fontsize=7.5); ax.invert_yaxis(); ax.set_xlim(0, 78)
    ax.set_xlabel("Spoofs accepted (%)", fontsize=8); ax.tick_params(axis="x", labelsize=7.5); ax.tick_params(axis="y", length=0)
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")
    save(fig, "pad_formats")


def lfw():
    d, s = json.loads((RESULTS / "lfw.json").read_text()), np.load(RESULTS / "lfw_scores.npz")
    fig, ax = plt.subplots(figsize=(3.4, 2.1))
    bins = np.linspace(-.3, 1, 90)
    ax.hist(s["scores"][~s["same"]], bins, color=ORANGE, alpha=.85, label="Different people")
    ax.hist(s["scores"][s["same"]], bins, color=BLUE, alpha=.85, label="Same person")
    ax.axvline(d["verification"]["arcface_aligned"]["threshold"], color=INK, lw=1, ls="--", label="Threshold")
    ax.set_xlabel("Cosine similarity", fontsize=8); ax.set_ylabel("LFW pairs", fontsize=8); ax.tick_params(labelsize=7.5); ax.legend(frameon=False, fontsize=7)
    save(fig, "lfw_scores")


def pad():
    fusion = json.loads(FUSION_FILE.read_text())
    a, b = np.load(RESULTS / "pad_celeba_scores.npz"), np.load(RESULTS / "pad_lcc_scores.npz")
    sets = [("CelebA-Spoof test people", fuse(a, fusion), a["kind"] == 0), ("LCC-FASD, never seen", fuse(b, fusion), b["live"])]
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.25), width_ratios=(1, 1, 1.05))
    for ax, (title, score, live) in zip(axes, sets):
        bins = np.linspace(0, 1, 41)
        for m, colour, label in ((~live, ORANGE, "Spoof"), (live, BLUE, "Live")):
            ax.hist(score[m], bins, weights=np.full(m.sum(), 100 / m.sum()), color=colour, alpha=.75, label=label)
        ax.axvline(fusion["threshold"], color=INK, lw=1, ls="--", label="Threshold")
        ax.set_yscale("log"); ax.set_ylim(.05, 150); ax.set_yticks([.1, 1, 10, 100], ["0.1", "1", "10", "100"]); ax.minorticks_off()
        ax.set_title(title, fontsize=8.5, fontweight="bold", loc="left"); ax.set_xlabel("Fused liveness score", fontsize=8)
    axes[0].set_ylabel("Share of images (%), log scale", fontsize=8); axes[0].legend(frameon=False, fontsize=7, loc="upper center")
    ax = axes[2]
    for (title, score, live), colour, name, at in zip(sets, (INK, GREY), ("CelebA-Spoof", "LCC-FASD"), ((17, 2.2), (16, 20))):
        cuts = np.unique(np.quantile(score, np.linspace(0, 1, 1500)))
        ax.plot([(score[~live] >= t).mean() * 100 for t in cuts], [(score[live] < t).mean() * 100 for t in cuts], color=colour)
        ax.plot((score[~live] >= fusion["threshold"]).mean() * 100, (score[live] < fusion["threshold"]).mean() * 100, "o", ms=6, color=colour, mec="white")
        ax.text(at[0] + 1, at[1], name, fontsize=7.5)
    ax.add_patch(plt.Rectangle((0, 0), 5, 5, fc="#d5dbe3", ec="none", zorder=0))
    ax.annotate("A3 target", (3, 3), (9, 7.5), fontsize=7, arrowprops=dict(arrowstyle="-", color=GREY, lw=.7))
    ax.set(xlim=(0, 40), ylim=(0, 40)); ax.set_xlabel("Spoofs accepted, APCER (%)", fontsize=8); ax.set_ylabel("Live rejected, BPCER (%)", fontsize=8)
    ax.set_title("Security against convenience", fontsize=8.5, fontweight="bold", loc="left")
    for ax in axes:
        ax.tick_params(labelsize=7.5)
    fig.tight_layout(); save(fig, "pad_scores")


if __name__ == "__main__":
    pipeline(), lfw(), pad(), formats()
