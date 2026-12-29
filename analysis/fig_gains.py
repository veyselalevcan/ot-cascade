"""Draw the AP gains between the three models on unseen PLCs with 95% intervals.

Reads the stored metrics files only; runs no simulation or training.
Output: figures/gains.png (draft) and gains.pdf (vector, for the paper).
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "figures")

# label, metrics file, row position, all scenarios included
ROWS = [
    ("C-Town, all scenarios", "ctown/metrics.json", 0.0, True),
    ("C-Town, 1 flagged removed", "ctown_resolved/eval.json", 0.8, False),
    ("Net6, all scenarios", "net6_resolved/metrics.json", 2.2, True),
    ("Net6, 4 flagged removed", "net6_resolved/metrics_excl_unbal.json", 3.0, False),
    ("Richmond, all scenarios", "pressure_rule_analyses/main/resampling.json", 4.4, True),
    ("Richmond, 8 flagged removed", "pressure_rule_analyses/main/resampling.json", 5.2, False),
]
# key, title, right limit; widths follow the limits so all panels share one scale
PANELS = [("graph-local", "Graph\nover local", 0.56),
          ("graph_dyn-local", "Graph + dynamics\nover local", 0.86),
          ("graph_dyn-graph", "Graph + dynamics\nover graph", 0.46)]
BLUE, INK, MUTED, GRID = "#257de0", "#191919", "#666666", "#e7e7e7"


def interval(key, label, path, full):
    """Mean and 95% interval of one gain, scenarios as the resampling unit."""
    if path.startswith("pressure_rule_analyses"):      # Richmond labels with the pressure rule
        with open(os.path.join(ROOT, "results", path), encoding="utf-8") as f:
            m = json.load(f)["all" if full else "without_flagged"]["main"]["by_scenario"]
        gain = {"graph-local": "graph_over_local", "graph_dyn-local": "over_local",
                "graph_dyn-graph": "over_graph"}[key]
        return m[gain]
    if key == "graph-local":
        case = label.split(",")[0].lower().replace("-", "")
        with open(os.path.join(ROOT, "results", "graph_only_gains", case + ".json"),
                  encoding="utf-8") as f:
            return json.load(f)["all" if full else "without_flagged"]["main"]["by_scenario"]
    with open(os.path.join(ROOT, "results", path), encoding="utf-8") as f:
        m = json.load(f)
    if "leave_plc_out" in m:
        return m["leave_plc_out"]["delta_ap"][key]
    # harm-definition file: A = over local, B = over graph
    return m["90/5|without_flagged"]["A" if key.endswith("local") else "B"]


def main():
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 8,
                         "font.sans-serif": ["Arial", "DejaVu Sans"],
                         "pdf.fonttype": 42, "text.color": INK})
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.8), sharey=True,
                             width_ratios=[p[2] + 0.04 for p in PANELS])
    for ax, (key, title, right) in zip(axes, PANELS):
        ax.axvline(0, color=MUTED, lw=1, zorder=1)
        for label, path, y, full in ROWS:
            d = interval(key, label, path, full)
            ax.plot([d["lo"], d["hi"]], [y, y], color=BLUE, lw=2, zorder=2,
                    solid_capstyle="round")
            ax.plot(d["mean"], y, "o", ms=4.5, mec=BLUE, mew=1.3, zorder=3,
                    mfc=BLUE if full else "white")
            ax.text(d["hi"] + 0.018, y, f"{d['mean']:+.3f}", va="center", color=INK,
                    bbox={"fc": "white", "ec": "none", "pad": 1})
            print(f"{key} | {label}: {d['mean']:+.3f} [{d['lo']:.3f}, {d['hi']:.3f}]")
        ax.set_title(title, fontsize=8.5, loc="left", color=INK)
        ax.set_xlabel("AP gain, unseen PLCs", color=MUTED)
        ax.set_xlim(-0.04, right)
        ax.set_xticks([x for x in (0, 0.2, 0.4, 0.6) if x < right])
        ax.set_ylim(5.8, -0.6)
        ax.set_yticks([r[2] for r in ROWS], [r[0] for r in ROWS])
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, colors=MUTED)
        for lab in ax.get_yticklabels():
            lab.set_color(INK)
        for side in ax.spines.values():
            side.set_visible(False)
    fig.tight_layout(w_pad=2)
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, "gains.png"), dpi=300)
    fig.savefig(os.path.join(OUT, "gains.pdf"))


if __name__ == "__main__":
    main()
