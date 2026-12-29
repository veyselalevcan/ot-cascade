"""Remaining Richmond values for the paper under the corrected label rule. Each is first reproduced with the original labels."""
import json
import os
import sys

import numpy as np
from sklearn.metrics import average_precision_score as ap_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pressure_rule as press  # noqa: E402
import harm_definition_eval as r  # noqa: E402
import single_plc as sp  # noqa: E402
import evaluate_feature_sets  # noqa: E402
from otc.cases import load_case  # noqa: E402
from otc.plant import plc_of  # noqa: E402

OUT = os.path.join(r.ROOT, "results", "pressure_rule_analyses", "main", "extra.json")
GAINS = {"over_local": ("graph_dyn", "local"), "over_graph": ("graph_dyn", "graph"),
         "over_rule": ("graph_dyn", "rule"), "graph_over_local": ("graph", "local")}


def gains(X, y, p, unit):
    col = {"scenario": X["scenario"], "change": X["scenario"].str.replace(r"@.*$", "", regex=True)}[unit]
    w = sp.draws(col.astype(str).to_numpy(dtype=str))
    h = (w * y).sum(axis=1)
    w = w[(h > 0) & (h < w.sum(axis=1))]
    b = {k: sp.weighted_ap(y, v, w) for k, v in p.items()}
    return {g: [round(float(v), 4) for v in ((b[a] - b[c]).mean(), *np.percentile(b[a] - b[c], [2.5, 97.5]))]
            for g, (a, c) in GAINS.items()}


def main():
    sets, owner, res = press.label_sets(), plc_of(load_case("richmond")[1]), {}
    for name in ("stored", "consistent"):
        for ver in r.VERSIONS:
            X = sets[f"{name}|{ver}"].reset_index(drop=True)
            y = (X["share90"] >= 0.05).astype(int).to_numpy()
            X["affected"] = y
            z = np.load(os.path.join(press.OUT, f"preds_{name}_{ver}_0.npz"))
            assert (z["y"] == y).all()
            p = {**{m: z[m] for m in r.MODELS}, "rule": X["g_m4a"].to_numpy()}
            one = ~X["plc_group"].str.contains("+", regex=False).to_numpy()
            X1, y1, p1 = X[one].reset_index(drop=True), y[one], {k: v[one] for k, v in p.items()}
            em = evaluate_feature_sets.emergent_mask(X)
            combos = {tuple((X[c] >= t).astype(int)) for c in ("share80", "share90", "share95") for t in (.05, .1, .2)}
            res[f"{name}|{ver}"] = {
                "harmed": int(y.sum()),
                "untrained_ap": {k: round(float(ap_score(y, X[c])), 4) for k, c in
                                 (("reach", "f_reach"), ("static", "f_static"), ("rule", "g_m4a"))},
                "one_plc": {"pairs": len(X1), "harmed": int(y1.sum()),
                            "plcs_with_harm": int(X1["plc_group"][y1 > 0].nunique()),
                            "ap": {k: round(float(ap_score(y1, v)), 4) for k, v in p1.items()},
                            "by_scenario": gains(X1, y1, p1, "scenario"), "by_change": gains(X1, y1, p1, "change")},
                "joint": int(em.sum()), "joint_recall": evaluate_feature_sets.recall_at_best_f1(X, p, em),
                "area_harm_rate": X.groupby("area")["affected"].mean().round(3).to_dict(),
                "distinct_label_sets": len(combos),
                "harmed_80_5": int((X["share80"] >= .05).sum()), "harmed_95_5": int((X["share95"] >= .05).sum())}
        X = sets[f"{name}|all"].reset_index(drop=True)
        X = X[X["area"] != "Z8"].reset_index(drop=True)
        X["affected"] = (X["share90"] >= 0.05).astype(int)
        y = X["affected"].to_numpy()
        p = r.predict(X, r.folds(X, owner))
        p = {**{m: np.asarray(p[m]) for m in r.MODELS}, "rule": X["g_m4a"].to_numpy()}
        res[f"{name}|no_weak_area"] = {"harmed": int(y.sum()), "ap": {k: round(float(ap_score(y, v)), 4) for k, v in p.items()},
                                       "gains": gains(X, y, p, "scenario")}
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    for k, v in res.items():
        print(k, json.dumps(v))


main()
