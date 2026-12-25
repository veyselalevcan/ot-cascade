"""Extra checks from stored predictions (no training). Added after the main results.

1. Gains with intervals that resample controller changes (both start times together)
   and, as a stricter check, whole PLC groups (all scenarios on the same PLC or PLC pair).
2. Gain of graph + dynamics over the rule-based score.
3. Average precision and gains on scenarios with a single controller.
Usage: python analysis/paper_checks.py <ctown|net6|richmond>
"""
import json
import os
import sys

import numpy as np
from sklearn.metrics import average_precision_score as ap

import harm_definition_eval as r
import evaluate_feature_sets

# six decimals instead of three, so that bounds near zero stay readable
evaluate_feature_sets.round = lambda v, n: round(v, 6)

PAIRS = {"over_local": ("graph_dyn", "local"), "over_graph": ("graph_dyn", "graph"),
         "over_rule": ("graph_dyn", "rule")}


def gains(X, s, cluster):
    X = X.assign(scenario=X[cluster]) if cluster != "scenario" else X
    return {k: evaluate_feature_sets.boot_diff(X, s, a, b) for k, (a, b) in PAIRS.items()}


def summary(X, s):
    y = (X.share90 >= 0.05).values.astype(int)
    return {"scenarios": int(X.scenario.nunique()), "changes": int(X.change_id.nunique()),
            "pairs": len(X), "harmed": int(y.sum()),
            "ap": {k: round(float(ap(y, v)), 4) for k, v in s.items()}}


def main(case):
    out = {}
    full = r.load(case)
    for ver in ("all", "without_flagged"):
        X = r.version(full, ver) if ver != "all" else full.reset_index(drop=True)
        p = np.load(os.path.join(r.res_dir(case), f"preds_90_5_{ver}.npz"))
        y = (X.share90 >= 0.05).values.astype(int)
        assert len(p["y"]) == len(X) and (p["y"].astype(int) == y).all(), "row order"
        X = X.assign(affected=y)
        s = {k: p[k] for k in ("local", "graph", "graph_dyn")}
        s["rule"] = X["g_m4a"].values
        one = ~X.plc_group.astype(str).str.contains("+", regex=False).values
        Xo = X[one].reset_index(drop=True)
        so = {k: v[one] for k, v in s.items()}
        out[ver] = {"main": {**summary(X, s), "by_scenario": gains(X, s, "scenario"),
                             "by_change": gains(X, s, "change_id"),
                             "by_plc_group": gains(X, s, "plc_group")},
                    "single_plc": {**summary(Xo, so), "by_scenario": gains(Xo, so, "scenario"),
                                   "by_change": gains(Xo, so, "change_id")}}
    with open(os.path.join(r.res_dir(case), "eval.json"), encoding="utf-8") as f:
        ref = json.load(f)
    for ver in out:  # the scenario-level gains must reproduce the stored ones
        for k, old in (("over_local", "A"), ("over_graph", "B")):
            for q, v in ref[f"90/5|{ver}"][old].items():
                assert abs(out[ver]["main"]["by_scenario"][k][q] - v) < 0.00051, (ver, k, q)
    d = os.path.join(r.ROOT, "results", "paper_checks")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, f"{case}.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
