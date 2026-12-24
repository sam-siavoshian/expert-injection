"""Architecture diagram for the paper (pure matplotlib)."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

HERE = os.path.dirname(os.path.abspath(__file__))
os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
fig, ax = plt.subplots(figsize=(9.2, 5.0))
ax.set_xlim(0, 11.6); ax.set_ylim(0, 6.6); ax.axis("off")

FROZEN = dict(fc="#eef1f5", ec="#5b6573", lw=1.2)
BRIDGE = dict(fc="#ffe4c2", ec="#c0661a", lw=1.4)


def box(x, y, w, h, text, style, fs=9.5, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", **style))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, weight="bold" if bold else "normal")


def arrow(p, q, color="#333333", ls="-", rad=0.0, lw=1.4):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=12, color=color, lw=lw, linestyle=ls,
                                 connectionstyle=f"arc3,rad={rad}"))


# language model column
ax.text(1.7, 6.3, "Language model (frozen)", ha="center", fontsize=10.5, weight="bold")
box(0.4, 0.3, 2.6, 0.6, "prompt tokens", dict(fc="white", ec="#5b6573", lw=1.0))
box(0.4, 1.25, 2.6, 1.0, "blocks 1 … L", FROZEN)
box(0.4, 4.2, 2.6, 1.0, "blocks L+1 … N", FROZEN)
box(0.4, 5.55, 2.6, 0.55, "next-token logits", dict(fc="white", ec="#5b6573", lw=1.0))
arrow((1.7, 0.9), (1.7, 1.25)); arrow((1.7, 5.2), (1.7, 5.55))
arrow((1.7, 2.25), (1.7, 4.2))
ax.text(1.55, 2.62, "h", fontsize=11, style="italic", ha="right")
ax.add_patch(plt.Circle((1.7, 3.55), 0.17, fc="white", ec="#c0661a", lw=1.4, zorder=5))
ax.text(1.7, 3.55, "+", ha="center", va="center", fontsize=12, color="#c0661a", zorder=6)

# bridge
box(3.75, 2.35, 1.5, 0.6, "Gate  g", BRIDGE, bold=True)
box(5.75, 2.35, 1.5, 0.6, "Write", BRIDGE, bold=True)
box(4.6, 3.25, 2.0, 0.6, "Read (cross-attn)", BRIDGE, bold=True)
arrow((1.87, 2.65), (3.75, 2.65), color="#c0661a")
ax.text(2.85, 2.8, "last-position state", fontsize=7.5, ha="center", color="#8a4a12")
arrow((5.25, 2.65), (5.75, 2.65), color="#c0661a")
arrow((4.6, 3.55), (1.87, 3.55), color="#c0661a")
ax.text(3.25, 3.68, "g · read-out", fontsize=7.5, ha="center", color="#8a4a12")

# expert column
ax.text(9.6, 6.3, "Expert (frozen, any architecture)", ha="center", fontsize=10.5, weight="bold")
box(8.3, 0.3, 2.6, 0.6, "observation x", dict(fc="white", ec="#5b6573", lw=1.0))
ys = [1.25, 2.25, 3.25, 4.25]
names = ["layer 1", "layer 2", "…", "head"]
for y, n in zip(ys, names):
    box(8.3, y, 2.6, 0.7, n, FROZEN)
box(8.3, 5.55, 2.6, 0.55, "expert output y (action)", dict(fc="white", ec="#5b6573", lw=1.0))
arrow((9.6, 0.9), (9.6, 1.25))
for a, b in zip(ys[:-1], ys[1:]):
    arrow((9.6, a + 0.7), (9.6, b))
arrow((9.6, 4.95), (9.6, 5.55))
# write arrows into expert
for y in (1.6, 2.6, 3.6):
    arrow((7.25, 2.65), (8.3, y), color="#c0661a", rad=0.0)
ax.text(7.2, 1.55, "gain γ, offset δ", fontsize=7.5, ha="center", color="#8a4a12")
# read arrows from expert
for y in (2.85, 3.85, 4.85):
    arrow((8.3, y), (6.6, 3.62), color="#1f6f8b", ls="--", lw=1.1)
ax.text(7.05, 4.75, "hidden activations", fontsize=7.5, ha="center", color="#1f6f8b")

box(4.0, 0.42, 0.45, 0.3, "", BRIDGE); ax.text(4.55, 0.57, "trained", fontsize=8.5, va="center")
box(5.6, 0.42, 0.45, 0.3, "", FROZEN); ax.text(6.15, 0.57, "frozen", fontsize=8.5, va="center")
fig.savefig(os.path.join(HERE, "figures", "architecture.pdf"), bbox_inches="tight")
fig.savefig(os.path.join(HERE, "figures", "architecture.png"), bbox_inches="tight", dpi=200)
print("ok")
