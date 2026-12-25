"""Collect the metrics across coupling levels and apply the rule fixed before the run."""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

LEVELS = [("results/ctown", 0.0), ("results/coupling/c033", 0.33), ("results/coupling/c067", 0.67),
          ("results/coupling/c100", 1.0)]
FULL_RANK = 49   # circuit rank of the unmodified C-Town graph


def main():
    rows = []
    for d, frac in LEVELS:
        p = os.path.join(ROOT, d)
        m = json.load(open(os.path.join(p, "metrics.json"), encoding="utf-8"))
        net = os.path.join(p, "network.json")
        nj = json.load(open(net, encoding="utf-8")) if os.path.exists(net) else {
            "circuit_rank": FULL_RANK, "baseline_underserved_junctions": None}
        lab = pd.read_csv(os.path.join(p, "labels.csv"))
        lp = m["leave_plc_out"]
        rows.append({
            "closed_frac": frac, "circuit_rank": nj["circuit_rank"],
            "base_underserved": nj.get("baseline_underserved_junctions"),
            "positives": int(lab["affected"].sum()),
            **{f"ap_{k}": v["ap"] for k, v in lp["metrics"].items()},
            **{f"d_{k.split('-')[1]}": v["mean"] for k, v in lp["delta_ap"].items()},
            **{f"d_{k.split('-')[1]}_ci": f"[{v['lo']:+.3f}, {v['hi']:+.3f}]"
               for k, v in lp["delta_ap"].items()},
        })
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    print(df[["closed_frac", "circuit_rank", "base_underserved", "positives", "ap_local", "ap_graph",
              "ap_graph_dyn", "ap_graph_dyn_rule", "ap_reach", "ap_static_v2"]].to_string(index=False))
    print(df[["closed_frac", "d_local", "d_local_ci", "d_graph", "d_graph_ci"]].to_string(index=False))
    rho_l = spearmanr(df["circuit_rank"], df["d_local"]).correlation
    rho_g = spearmanr(df["circuit_rank"], df["d_graph"]).correlation
    hi, lo = df.iloc[0], df.iloc[-1]
    support = (hi["d_local"] > lo["d_local"]) and rho_l >= 0.8
    print(f"Spearman(circuit rank, dAP vs local) = {rho_l:.2f}; vs graph = {rho_g:.2f}")
    print("verdict:", "SUPPORT" if support else "NOT SUPPORTED")
    os.makedirs(os.path.join(ROOT, "results", "coupling"), exist_ok=True)
    df.to_csv(os.path.join(ROOT, "results", "coupling", "summary.csv"), index=False)
    json.dump({"spearman_dlocal": rho_l, "spearman_dgraph": rho_g, "support": bool(support)},
              open(os.path.join(ROOT, "results", "coupling", "verdict.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
