"""Draw the study in one figure: an attack on the C-Town graph, the predictions, the overall result.

Reads the C-Town map, one stored example scenario and the stored metrics; runs no simulation or
training. Output: figures/summary.png.
"""
import json
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
from matplotlib.collections import LineCollection
from matplotlib.patches import FancyBboxPatch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RED, INK, MUTED, GRID = "#d03b3b", "#191919", "#666666", "#e7e7e7"
WATER, PIPE = "#86b6ef", "#c9ced6"
MODELS = [("local", "Local", "#a9adb5"), ("graph", "Graph", "#6da7ec"),
          ("graph_dyn", "Graph +\ndynamics", "#184f95")]
PLC5_PUMPS = ("PU8", "PU10", "PU11")


def read(*parts):
    with open(os.path.join(ROOT, "results", *parts), encoding="utf-8") as f:
        return json.load(f)


def read_map():
    """Sections of the EPANET file as lists of fields."""
    sec, cur = defaultdict(list), None
    with open(os.path.join(ROOT, "data", "ctown", "ctown_map.inp"), encoding="latin-1") as f:
        for line in f:
            line = line.split(";")[0].strip()
            if line.startswith("["):
                cur = line.strip("[]")
            elif line:
                sec[cur].append(line.split())
    return sec


def overall_ap():
    """Average precision per network and model, unseen controllers."""
    ctown = read("ctown_resolved", "eval.json")["90/5|all"]
    keys = [m[0] for m in MODELS]
    return {"C-Town": {k: ctown["ap_" + k] for k in keys},
            "Net6": find_ap(read("net6_resolved", "verdict.json"), keys),
            "Richmond": find_ap(read("pressure_rule_analyses", "main", "resampling.json")["all"], keys)}


def find_ap(node, keys):
    """First block in a stored metrics file that holds one plain value per model."""
    if isinstance(node, dict):
        if all(isinstance(node.get(k), float) for k in keys):
            return {k: node[k] for k in keys}
        for v in node.values():
            hit = find_ap(v, keys)
            if hit:
                return hit
    return None


def heading(fig, x, y, n, title, sub):
    fig.text(x, y, str(n), fontsize=12, weight="bold", color="white", ha="center", va="center",
             bbox=dict(boxstyle="circle,pad=0.28", fc=INK, ec="none"))
    fig.text(x + 0.02, y, title, fontsize=13.5, weight="bold", color=INK, va="center")
    fig.text(x + 0.02, y - 0.04, sub, fontsize=10.5, color=MUTED, va="center")


def draw_map(ax, sec, example):
    xy = {r[0]: (float(r[1]), float(r[2])) for r in sec["COORDINATES"]}
    area = {r[0]: r[3].replace("_pat", "") for r in sec["JUNCTIONS"] if len(r) > 3 and float(r[2]) > 0}
    links = [r[:3] for s in ("PIPES", "PUMPS", "VALVES") for r in sec[s]]
    # part of the graph that loses its connection to the reservoir when the pump stations of PLC5
    # stop; PU9 stands in the same station, has no controller and is closed in the map
    g = nx.Graph([(a, b) for n, a, b in links if n not in PLC5_PUMPS + ("PU9",)])
    fed = nx.node_connected_component(g, sec["RESERVOIRS"][0][0])
    lost = {area[n] for n in area if n not in fed}
    assert lost == {a for a, v in example["areas"].items() if v["affected"]}
    for cut, color, lw in ((False, PIPE, 1.3), (True, RED, 1.7)):
        ax.add_collection(LineCollection([(xy[a], xy[b]) for _, a, b in links
                                          if (a not in fed or b not in fed) == cut],
                                         colors=color, lw=lw, alpha=0.55 if cut else 1, zorder=1))
    for cut, color in ((False, WATER), (True, RED)):
        p = [xy[n] for n in area if (n not in fed) == cut]
        ax.scatter(*zip(*p), s=17, color=color, lw=0, zorder=2)
    ax.scatter(*zip(*[xy[r[0]] for r in sec["TANKS"]]), s=52, marker="s", color="white", ec=INK, lw=1.3, zorder=3)
    rx, ry = xy[sec["RESERVOIRS"][0][0]]
    ax.scatter(rx, ry, s=110, marker="v", color=INK, zorder=3)
    ax.annotate("Water source", (rx, ry), (0, -10), textcoords="offset points", ha="center",
                va="top", fontsize=10, color=INK)
    pumps = [xy[r[1]] for r in sec["PUMPS"] if r[0] in PLC5_PUMPS]
    ax.scatter(*zip(*pumps), s=130, marker="X", color=INK, ec="white", lw=1.2, zorder=5)
    box = (-245640, 150170)
    for p in pumps:
        ax.annotate("", p, box, arrowprops=dict(arrowstyle="-", ls=(0, (3, 2)), color=INK, lw=1.1,
                                                shrinkB=7), zorder=4)
    ax.text(*box, "Attacked\ncontroller PLC5\nstops its pumps", fontsize=10, weight="bold", color="white",
            ha="center", va="center", zorder=6, bbox=dict(boxstyle="round,pad=0.45", fc=INK, ec="none"))
    spots = {"DMA1": (-248510, 147610), "DMA2": (-246050, 151200), "DMA3": (-245700, 148850),
             "DMA4": (-248770, 148330), "DMA5": (-248500, 150900)}
    for a, p in spots.items():
        v = example["areas"][a]
        t = f"{a}\nshort of water\nafter {v['tth_min'] // 60} h {v['tth_min'] % 60} min" if v["affected"] else a
        ax.text(*p, t, fontsize=10.5, weight="bold" if v["affected"] else "normal", color=INK,
                ha="center", va="center", linespacing=1.25, zorder=6,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
    ax.annotate("", (-247960, 148690), (-248400, 148430), zorder=6,
                arrowprops=dict(arrowstyle="-", color=RED, lw=1.2))
    ax.set_aspect("equal")
    ax.margins(0.03)
    ax.axis("off")


def draw_predictions(ax, example):
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#f1f5fb", "#86b6ef", "#184f95"])
    names = sorted(example["areas"])
    for c, title in enumerate([m[1] for m in MODELS] + ["Simulated\noutcome"]):
        ax.text(c + 0.5, -0.15, title, ha="center", va="bottom", fontsize=10.5, color=INK, linespacing=1.1)
    for r, a in enumerate(names):
        v = example["areas"][a]
        ax.text(-0.12, r + 0.5, a, ha="right", va="center", fontsize=10.5, color=INK,
                weight="bold" if v["affected"] else "normal")
        for c, (key, _, _) in enumerate(MODELS):
            ax.add_patch(FancyBboxPatch((c + 0.05, r + 0.08), 0.9, 0.84, fc=cmap(v[key]), ec="none",
                                        boxstyle="round,pad=0,rounding_size=0.08"))
            ax.text(c + 0.5, r + 0.5, f"{100 * v[key]:.0f}%", ha="center", va="center", fontsize=11,
                    color="white" if v[key] > 0.6 else INK)
        ax.scatter(3.2, r + 0.5, s=60, color=RED if v["affected"] else WATER, lw=0)
        ax.text(3.32, r + 0.5, "Short" if v["affected"] else "Supplied", va="center", fontsize=10.5,
                color=INK, weight="bold" if v["affected"] else "normal")
    ax.set_xlim(-0.6, 4)
    ax.set_ylim(5, 0)
    ax.axis("off")


def draw_overall(ax, ap):
    for y, (net, v) in enumerate(ap.items()):
        ax.plot([v["local"], v["graph_dyn"]], [y, y], color=PIPE, lw=2, zorder=1)
        for key, _, color in MODELS:
            ax.scatter(v[key], y, s=95, color=color, ec="white", lw=1.4, zorder=3)
        ax.text(v["local"] - 0.02, y, f"{v['local']:.2f}", ha="right", va="center", fontsize=10.5, color=INK)
        ax.text(v["graph_dyn"] + 0.02, y, f"{v['graph_dyn']:.2f}", ha="left", va="center", fontsize=10.5, color=INK)
    for key, label, color in MODELS:
        ax.scatter([], [], s=70, color=color, label=label.replace("\n", " "))
    ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 0.98), ncol=3, frameon=False, fontsize=10.5,
              handletextpad=0.2, columnspacing=1.4, borderaxespad=0)
    ax.set_yticks(range(3), list(ap), fontsize=10.5, color=INK)
    ax.set_xlim(0.3, 1.05)
    ax.set_xticks([0.4, 0.6, 0.8, 1.0])
    ax.set_ylim(2.5, -0.5)
    ax.tick_params(length=0, labelsize=10.5)
    ax.tick_params(axis="x", colors=MUTED)
    ax.set_xlabel("Average precision, controllers not seen in training (1 is perfect)", fontsize=10, color=MUTED)
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)


def main():
    plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"]})
    example = read("ctown_resolved", "example_plc5.json")
    fig = plt.figure(figsize=(12, 6.9), facecolor="white")
    heading(fig, 0.025, 0.955, 1, "An attack spreads through the network graph",
            "One simulated attack on the C-Town water network")
    draw_map(fig.add_axes([0.005, 0.045, 0.52, 0.85]), read_map(), example)
    heading(fig, 0.56, 0.955, 2, "Which areas will run short of water?",
            "Predicted risk for this attack; PLC5 was not in the training data")
    draw_predictions(fig.add_axes([0.545, 0.47, 0.445, 0.355]), example)
    heading(fig, 0.56, 0.405, 3, "Graph and dynamics improve the prediction",
            "All 1,728 attack scenarios on three networks")
    draw_overall(fig.add_axes([0.63, 0.085, 0.35, 0.21]), overall_ap())
    fig.legend(handles=[plt.Line2D([], [], marker=m, color="none", mfc=f, mec=e, ms=8, label=t)
                        for m, f, e, t in (("o", WATER, WATER, "Customers supplied"), ("o", RED, RED, "Customers short of water"),
                                           ("s", "white", INK, "Tank"), ("X", INK, INK, "Pump of PLC5"))],
               loc="lower left", bbox_to_anchor=(0.005, 0.0), ncol=4, frameon=False, fontsize=10,
               handletextpad=0.1, columnspacing=1.2)
    os.makedirs(os.path.join(ROOT, "figures"), exist_ok=True)
    fig.savefig(os.path.join(ROOT, "figures", "summary.png"), dpi=200)


if __name__ == "__main__":
    main()
