"""Diagram of the convex graft (pure matplotlib)."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
HERE = os.path.dirname(os.path.abspath(__file__))
fig, ax = plt.subplots(figsize=(9.6, 4.9)); ax.set_xlim(0, 12.4); ax.set_ylim(0, 6.6); ax.axis("off")
FROZEN = dict(fc="#eef1f5", ec="#5b6573", lw=1.2); FIT = dict(fc="#ffe4c2", ec="#c0661a", lw=1.4); PLAIN = dict(fc="white", ec="#5b6573", lw=1.0)
OR, BL = "#c0661a", "#1f6f8b"
def box(x, y, w, h, text, style, fs=9.2, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", **style))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, weight="bold" if bold else "normal")
def arrow(p, q, color="#333333", ls="-", rad=0.0, lw=1.4):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=12, color=color, lw=lw, linestyle=ls, connectionstyle=f"arc3,rad={rad}"))
# language model
ax.text(1.6, 6.3, "Language model (frozen)", ha="center", fontsize=10.5, weight="bold")
box(0.3, 0.3, 2.6, 0.55, "prompt tokens", PLAIN); box(0.3, 1.2, 2.6, 0.9, "blocks 1 … L", FROZEN); box(0.3, 3.3, 2.6, 0.9, "blocks L+1 … N", FROZEN)
box(0.3, 5.45, 2.6, 0.55, "next-token logits", PLAIN)
arrow((1.6, 0.85), (1.6, 1.2)); arrow((1.6, 2.1), (1.6, 3.3)); arrow((1.6, 4.2), (1.6, 4.62)); arrow((1.6, 4.98), (1.6, 5.45))
ax.add_patch(plt.Circle((1.6, 4.8), 0.17, fc="white", ec=OR, lw=1.4, zorder=5)); ax.text(1.6, 4.8, "+", ha="center", va="center", fontsize=12, color=OR, zorder=6)
ax.text(1.45, 2.62, "state c", fontsize=9, style="italic", ha="right")
# fitted parts
box(3.9, 2.35, 2.5, 0.7, "1  Selector\n(logistic regression)", FIT, fs=8.6, bold=True)
box(7.0, 2.35, 2.0, 0.7, "2  Solved write\n" + r"$(\gamma^{(k)},\delta^{(k)})$", FIT, fs=8.6, bold=True)
box(5.9, 4.45, 2.6, 0.7, "3  Probes on the expert\n(logistic regression)", FIT, fs=8.6, bold=True)
arrow((1.77, 2.7), (3.9, 2.7), color=OR); arrow((6.4, 2.7), (7.0, 2.7), color=OR)
ax.text(6.7, 2.86, "k", fontsize=8.5, ha="center", color="#8a4a12", style="italic")
arrow((5.15, 3.05), (6.5, 4.45), color=OR, lw=1.1); ax.text(5.0, 3.75, "which question", fontsize=7.5, ha="center", color="#8a4a12")
arrow((5.9, 4.8), (1.77, 4.8), color=OR); ax.text(3.8, 4.95, "4  answer: offset on the logits", fontsize=7.8, ha="center", color="#8a4a12")
ax.text(5.15, 1.72, "class = unrelated:  nothing runs,\nthe output is the base model's", fontsize=7.8, ha="center", color="#8a4a12")
# expert
ax.text(10.75, 6.3, "Expert (frozen)", ha="center", fontsize=10.5, weight="bold")
box(9.6, 0.3, 2.3, 0.55, "observation x", PLAIN); box(9.6, 1.2, 2.3, 0.9, "hidden layers", FROZEN)
box(9.6, 2.45, 2.3, 0.5, "a   (last hidden layer)", PLAIN, fs=8.6); box(9.6, 3.3, 2.3, 0.9, "linear head  W a + b", FROZEN); box(9.6, 5.45, 2.3, 0.55, "expert output y", PLAIN)
arrow((10.75, 0.85), (10.75, 1.2)); arrow((10.75, 2.1), (10.75, 2.45)); arrow((10.75, 2.95), (10.75, 3.3)); arrow((10.75, 4.2), (10.75, 5.45))
arrow((9.0, 2.7), (9.6, 2.7), color=OR)
arrow((9.6, 1.5), (8.5, 4.6), color=BL, ls="--", lw=1.1, rad=-0.3); arrow((9.6, 2.9), (8.5, 4.9), color=BL, ls="--", lw=1.1, rad=-0.2)
ax.text(7.55, 3.7, "activations\nafter the write", fontsize=7.5, ha="center", color=BL)
box(3.6, 0.38, 0.45, 0.3, "", FIT); ax.text(4.15, 0.53, "fitted by convex solves", fontsize=8.3, va="center")
box(6.6, 0.38, 0.45, 0.3, "", FROZEN); ax.text(7.15, 0.53, "frozen", fontsize=8.3, va="center")
fig.savefig(os.path.join(HERE, "figures", "convex_graft.pdf"), bbox_inches="tight"); fig.savefig(os.path.join(HERE, "figures", "convex_graft.png"), bbox_inches="tight", dpi=200); print("ok")
