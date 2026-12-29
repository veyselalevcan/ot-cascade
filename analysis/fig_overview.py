"""Draw the overview of the study: inputs, three information sets, model, prediction and labels.

A schematic only; reads no results. Output: figures/overview.png (draft) and overview.pdf.
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "figures")
BLUE, INK, MUTED, GREY = "#257de0", "#191919", "#666666", "#f3f3f3"

plt.rcParams.update({"font.family": "Arial", "font.size": 8, "pdf.fonttype": 42})
fig, ax = plt.subplots(figsize=(7.16, 3.05))
ax.set_xlim(0, 716)
ax.set_ylim(0, 305)
ax.axis("off")
fig.subplots_adjust(0, 0, 1, 1)


def box(x, y, w, h, title, body, edge=INK, dashed=False, fill="white"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=5", fc=fill,
                                ec=edge, lw=1.0, ls="--" if dashed else "-"))
    ax.text(x + 9, y + h - 9, title, va="top", weight="bold", color=INK)
    ax.text(x + 9, y + h - 24, body, va="top", color=INK, linespacing=1.3)


def arrow(points, dashed=False):
    xs, ys = zip(*points)
    ls = "--" if dashed else "-"
    ax.plot(xs[:-1], ys[:-1], color=MUTED, lw=1.0, ls=ls)
    ax.annotate("", xy=points[-1], xytext=points[-2],
                arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.0, ls=ls, shrinkA=0, shrinkB=0))


for x, name in ((8, "Inputs"), (205, "Information sets"), (445, "Learning"), (590, "Output")):
    ax.text(x, 293, name, color=MUTED, va="center")

box(8, 188, 150, 84, "Controller change", "One or two PLCs: devices\nforced open or closed,\nor level limits moved")
box(8, 88, 150, 84, "Attack-free simulation", "Mean flows, tank volumes,\npump capacity and\nnetwork graph")

box(205, 216, 190, 56, "Local", "Change, device and area", fill=GREY)
box(205, 152, 190, 56, "Graph", "Local + reach and static risk score", fill=GREY)
box(205, 88, 190, 56, "Graph + dynamics", "Graph + source share, spare pump\ncapacity, storage time, rule score", edge=BLUE, fill=GREY)

box(445, 128, 105, 104, "Random forest", "Same settings for\nall three sets.\nTested on PLCs\nleft out of training")
box(590, 128, 118, 104, "Harm per area", "Will customers in\nthis area lose\nadequate supply?\nYes or no")

box(205, 10, 190, 56, "Attacked simulation", "Actual supply at every junction", dashed=True)
box(445, 10, 263, 56, "Labels", "An area is harmed when at least 5% of its\ndemand junctions are under-served", dashed=True)

for y in (244, 180, 116):
    arrow([(158, 230), (181, 230), (181, y), (205, y)])
    arrow([(158, 130), (181, 130), (181, y), (205, y)])
    arrow([(395, y), (420, y), (420, 180), (445, 180)])
arrow([(550, 180), (590, 180)])
arrow([(3, 230), (3, 38), (205, 38)], dashed=True)
ax.plot([3, 8], [230, 230], color=MUTED, lw=1.0, ls="--")
arrow([(395, 38), (445, 38)], dashed=True)
arrow([(497, 66), (497, 128)], dashed=True)
arrow([(649, 66), (649, 128)], dashed=True)
ax.text(503, 97, "training", color=MUTED, va="center")
ax.text(643, 97, "scoring", color=MUTED, va="center", ha="right")

for ext in ("png", "pdf"):
    fig.savefig(os.path.join(OUT, "overview." + ext), dpi=300)
print("saved")
