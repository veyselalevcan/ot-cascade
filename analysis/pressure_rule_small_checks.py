"""Three small Richmond checks from the stored ten-seed predictions: whole-PLC resampling of the
single-PLC scenarios, the model without the score against the score, and the pairs added at 80%/5%.
Run with the original labels first; those values must match the ones printed in the paper."""
import json
import os
import sys

import numpy as np

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
import pressure_rule as press  # noqa: E402
import single_plc as sp  # noqa: E402

r, OUT = press.r, os.path.join("results", "pressure_rule_analyses", "main", "small_checks.json")


def low(X, y, a, b, unit):
    w = sp.draws(X[unit].astype(str).to_numpy(dtype=str))
    h = (w * y).sum(axis=1)
    w = w[(h > 0) & (h < w.sum(axis=1))]
    d = sp.weighted_ap(y, a, w) - sp.weighted_ap(y, b, w)
    return float(d.mean()), float(np.percentile(d, 2.5))


def main():
    sets, res = press.label_sets(), {}
    for name in ("stored", "consistent"):
        for ver in r.VERSIONS:
            X = sets[f"{name}|{ver}"].reset_index(drop=True)
            y = (X["share90"] >= 0.05).astype(int).to_numpy()
            one = ~X["plc_group"].str.contains("+", regex=False).to_numpy()
            X1, y1 = X[one].reset_index(drop=True), y[one]
            got = {k: [] for k in ("one_plc_over_local", "one_plc_over_graph", "noscore_over_rule")}
            for i in range(10):
                z = np.load(os.path.join(press.OUT, f"preds_{name}_{ver}_{i}.npz"))
                assert (z["y"] == y).all()
                for k, m in (("one_plc_over_local", "local"), ("one_plc_over_graph", "graph")):
                    got[k].append(low(X1, y1, z["graph_dyn"][one], z[m][one], "plc_group"))
                got["noscore_over_rule"].append(low(X, y, z["new"], X["g_m4a"].to_numpy(), "scenario"))
            o = {k: {"mean": round(float(np.mean([m for m, _ in v])), 4), "seeds_above_zero": sum(q > 0 for _, q in v)}
                 for k, v in got.items()}
            add = X[(X["share80"] >= .05) & (X["share90"] < .05)]
            o["added_80_5"] = {"pairs": len(add), "by_area": add["area"].value_counts().to_dict()}
            res[f"{name}|{ver}"] = o
            print(name, ver, json.dumps(o), flush=True)
    json.dump(res, open(OUT, "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()