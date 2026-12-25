"""Gain of the graph model alone over the local model, with 95% intervals.

Reads stored predictions only (no simulation, no training). Added after the main
results. Harm is the main definition (90% service, 5% of junctions).
Usage: python analysis/graph_only_gains.py <ctown|richmond|net6>
Output: results/graph_only_gains/<case>.json

C-Town without flagged scenarios uses the labels after the stricter solver runs
(results/ctown_resolved, one scenario removed), as the paper tables do.
"""
import json
import os
import sys

import numpy as np

import paper_checks as pc
import harm_definition_eval as r

pc.PAIRS = {"graph_over_local": ("graph", "local")}
OUT = os.path.join(r.ROOT, "results", "graph_only_gains")


def source(case, ver):
    """Stored label table and result folder for one row of the paper tables."""
    if case == "ctown" and ver == "without_flagged":
        r.STORED["ctown"] = "ctown_resolved"
        r.res_dir = lambda c: os.path.join(r.ROOT, "results", "ctown_resolved")
    return r.load(case), r.res_dir(case)


def analyse(case, ver):
    full, folder = source(case, ver)
    X = r.version(full, ver) if ver != "all" else full.reset_index(drop=True)
    with np.load(os.path.join(folder, f"preds_90_5_{ver}.npz")) as p:
        s = {k: p[k] for k in ("local", "graph")}
        stored_y = p["y"].astype(int)
    y = (X.share90 >= 0.05).values.astype(int)
    assert len(stored_y) == len(X) and (stored_y == y).all(), "row order"
    X = X.assign(affected=y)
    one = ~X.plc_group.astype(str).str.contains("+", regex=False).values
    Xo = X[one].reset_index(drop=True)
    so = {k: v[one] for k, v in s.items()}

    def block(X, s, clusters):
        return {**pc.summary(X, s),
                **{f"by_{c}": pc.gains(X, s, c)["graph_over_local"] for c in clusters}}

    out = {"main": block(X, s, ("scenario", "change_id", "plc_group")),
           "single_plc": block(Xo, so, ("scenario", "change_id"))}
    # The stored study has graph + dynamics over local (A) and over graph (B).
    # With the same resamples, A - B is the gain of graph over local.
    with open(os.path.join(folder, "eval.json"), encoding="utf-8") as f:
        ref = json.load(f)[f"90/5|{ver}"]
    m = out["main"]
    assert abs(m["ap"]["local"] - ref["ap_local"]) < 0.00056, "local AP"
    assert abs(m["ap"]["graph"] - ref["ap_graph"]) < 0.00056, "graph AP"
    assert abs(m["by_scenario"]["mean"] - (ref["A"]["mean"] - ref["B"]["mean"])) < 0.0011, "gain"
    return out


def main(case):
    out = {ver: analyse(case, ver) for ver in ("all", "without_flagged")}
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, f"{case}.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    for ver, o in out.items():
        for part, d in o.items():
            print(case, ver, part, d["scenarios"], d["ap"],
                  {k: v for k, v in d.items() if k.startswith("by_")})


if __name__ == "__main__":
    main(sys.argv[1])
