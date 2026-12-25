"""Replication summary: apply the rule fixed before the run to Net6 results.

Usage: python analysis/summarize_net6.py [results/net6_first_run]
Reads metrics.json (main) and metrics_excl_unbal.json (sensitivity), writes verdict.json.
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MIN_POS = 30
MAX_FAILED = 0.05


def verdict(m):
    if m["n_positive_pairs"] < MIN_POS:
        return "yetersiz veri"
    dl = m["leave_plc_out"]["delta_ap"]["graph_dyn-local"]
    dg = m["leave_plc_out"]["delta_ap"]["graph_dyn-graph"]
    if dl["lo"] > 0 and dg["lo"] > 0:
        return "tekrar edildi"
    if dl["lo"] > 0:
        return "kismi"
    return "tekrar edilmedi"


def per_area_auc(path):
    X = pd.read_csv(path)
    out = {}
    for a, g in X.groupby("area"):
        y = g["affected"].values
        if 0 < y.sum() < len(y):
            out[a] = {"n_pos": int(y.sum()),
                      "local": round(float(roc_auc_score(y, g["p_leave_plc_out_local"])), 3),
                      "graph_dyn": round(float(roc_auc_score(y, g["p_leave_plc_out_graph_dyn"])), 3)}
        else:
            out[a] = {"n_pos": int(y.sum())}
    return out


def main():
    d = os.path.join(ROOT, sys.argv[1] if len(sys.argv) > 1 else "results/net6_first_run")
    src = d if os.path.exists(os.path.join(d, "failed.json")) else os.path.join(ROOT, "results", "net6_first_run")  # the re-solve reuses these scenarios
    failed = json.load(open(os.path.join(src, "failed.json"), encoding="utf-8"))
    n_total = len(json.load(open(os.path.join(src, "scenarios.json"), encoding="utf-8"))) + len(failed)
    out = {"n_scenarios_total": n_total, "n_failed": len(failed),
           "failed_frac": round(len(failed) / n_total, 4)}
    for tag, fn, feat in (("main", "metrics.json", "features_with_preds.csv"),
                          ("excl_unbalanced", "metrics_excl_unbal.json", "features_with_preds_excl_unbal.csv")):
        p = os.path.join(d, fn)
        if not os.path.exists(p):
            continue
        m = json.load(open(p, encoding="utf-8"))
        v = verdict(m)
        if out["failed_frac"] > MAX_FAILED:
            v = "yetersiz veri"
        lpo = m["leave_plc_out"]
        out[tag] = {"verdict": v, "n_scenarios": m["n_scenarios"], "n_positive_pairs": m["n_positive_pairs"],
                    "n_unbalanced_scenarios": m["n_unbalanced_scenarios"],
                    "leave_plc_out_ap": {k: lpo["metrics"][k]["ap"] for k in lpo["metrics"]},
                    "leave_plc_out_auc": {k: lpo["metrics"][k]["auc"] for k in lpo["metrics"]},
                    "grouped_cv_ap": {k: m["grouped_cv"]["metrics"][k]["ap"] for k in m["grouped_cv"]["metrics"]},
                    "delta_ap_lpo": lpo["delta_ap"], "delta_ap_gcv": m["grouped_cv"]["delta_ap"],
                    "tth": m["tth"], "per_area_auc_lpo": per_area_auc(os.path.join(d, feat))}
    if "main" in out and "excl_unbalanced" in out and out["main"]["verdict"] != out["excl_unbalanced"]["verdict"]:
        out["final"] = "kismi (ana ve duyarlilik analizi farkli)"
    else:
        out["final"] = out.get("main", {}).get("verdict")
    with open(os.path.join(d, "verdict.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
