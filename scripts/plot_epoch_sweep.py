#!/usr/bin/env python3
"""Plot downstream top-1 vs. pretraining epoch (results/epoch_sweep.json) -> results/epoch_sweep.png / .svg."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SERIES = [("ResNet-50", "#2a78d6"), ("ViT-S/16", "#eb6834"), ("ViT-B/16", "#1baf7a")]  # validated categorical slots 1-3
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"
PANELS = [("full", "A. Full IN-100 train set (127k imgs), 50-ep fine-tune"),
          ("lowdata", "B. Low-data: 10% of IN-100 train (12.7k imgs), 100-ep fine-tune")]


def main():
    data = json.load(open(os.path.join(ROOT, "results/epoch_sweep.json")))
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), dpi=160, facecolor=SURFACE, sharex=True)
    for ax, (proto, title) in zip(axes, PANELS):
        ax.set_facecolor(SURFACE)
        for name, color in SERIES:
            pts = data.get(proto, {}).get(name, {})
            if not pts:
                continue
            xs = sorted(int(e) for e in pts)
            ys = [pts[str(e)]["top1"] for e in xs]
            ax.plot(xs, ys, color=color, linewidth=2, marker="o", markersize=6, markerfacecolor=color,
                    markeredgecolor=SURFACE, markeredgewidth=1.5, label=name, zorder=3, clip_on=False)
            ax.annotate(f"{name}  {ys[-1]:.1f}", (xs[-1], ys[-1]), xytext=(6, 0), textcoords="offset points",
                        va="center", fontsize=9, color=INK)
        ax.set_title(title, fontsize=11, color=INK, loc="left", pad=10)
        ax.set_xlabel("I-JEPA pretraining epochs (ImageNet-1k), square-root axis", color=INK2, fontsize=9.5)
        ax.set_xscale("function", functions=(lambda x: x ** 0.5, lambda x: x ** 2))
        ax.set_xticks([0, 1, 3, 10, 20, 40, 60, 80, 100])
        ax.set_xticklabels(["0", "1", "3", "10", "20", "40", "60", "80", "100"], fontsize=8.5, color=INK2)
        ax.tick_params(axis="y", labelsize=8.5, colors=INK2, length=0)
        ax.tick_params(axis="x", colors=INK2, length=0)
        ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.set_xlim(0, 125)
    axes[0].set_ylabel("ImageNet-100 val top-1 (%)", color=INK2, fontsize=9.5)
    axes[0].set_ylim(60, 93)
    axes[1].set_ylim(25, 88)
    axes[0].legend(frameon=False, fontsize=9, loc="lower right", labelcolor=INK)
    fig.suptitle("Downstream accuracy vs. I-JEPA pretraining epoch (full fine-tuning; 0 = random init)",
                 fontsize=12.5, color=INK, x=0.01, ha="left", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    for ext in ("png", "svg"):
        fig.savefig(os.path.join(ROOT, f"results/epoch_sweep.{ext}"), facecolor=SURFACE)
    print("saved results/epoch_sweep.png / .svg")


if __name__ == "__main__":
    main()
