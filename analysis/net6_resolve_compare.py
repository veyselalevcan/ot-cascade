"""Compare the re-solved labels with the first run and apply the criteria fixed before the run.

  python analysis/net6_resolve_compare.py results/net6_resolved_smoke
Writes stage_a.json next to rows.csv.
"""
import json
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main(out):
    rows = pd.read_csv(os.path.join(out, "rows.csv"))
    first_run = pd.read_csv(os.path.join(ROOT, "results", "net6_first_run", "labels.csv"))[
        ["scenario", "area", "affected", "tth_min"]].rename(columns={"affected": "first_aff", "tth_min": "first_tth"})
    df = rows.merge(first_run, on=["scenario", "area"], how="left")
    res = {"controls": {}, "unbalanced": {}}

    ctrl = df[df["group"] == "control"]
    for rung, g in ctrl.groupby("rung"):
        pos = g[g["first_aff"] == 1]
        res["controls"][rung] = {
            "pairs": int(len(g)),
            "agreement": round(float((g["affected"] == g["first_aff"]).mean()), 4),
            "first_run_positives": int(len(pos)), "positives_kept": int((pos["affected"] == 1).sum()),
            "unbalanced_scenarios": int(g.groupby("scenario")["unbalanced"].max().sum())}
        c = res["controls"][rung]
        c["pass"] = c["agreement"] >= 0.98 and c["positives_kept"] == c["first_run_positives"]

    unb = df[df["group"] == "unbalanced"]
    n_sc = unb["scenario"].nunique()
    # the label used for each scenario: the first rung without an unbalanced warning
    final = []
    for sid, g in unb.groupby("scenario"):
        ok = g[g["unbalanced"] == 0]
        if len(ok):
            rung = sorted(ok["rung"].unique())[0]
            final.append(ok[ok["rung"] == rung])
    conv = pd.concat(final) if final else unb.iloc[0:0]
    n_conv = conv["scenario"].nunique()
    pos = conv[conv["first_aff"] == 1]
    both = conv[(conv["first_aff"] == 1) & (conv["affected"] == 1)]
    res["unbalanced"] = {
        "scenarios": int(n_sc), "converged": int(n_conv),
        "converged_by_rung": conv.groupby("rung")["scenario"].nunique().to_dict(),
        "convergence_rate": round(n_conv / n_sc, 3) if n_sc else None,
        "first_run_positive_pairs_in_converged": int(len(pos)),
        "positives_kept": int((pos["affected"] == 1).sum()),
        "persistence": round(float((pos["affected"] == 1).mean()), 3) if len(pos) else None,
        "new_positives": int(((conv["first_aff"] == 0) & (conv["affected"] == 1)).sum()),
        "median_tth_change_min": (float((both["tth_min"] - both["first_tth"]).median()) if len(both) else None)}
    u = res["unbalanced"]
    p = u["persistence"]
    u["verdict"] = ("solver settings insufficient" if (u["convergence_rate"] or 0) < 0.5 else
                    "no positives to judge" if p is None else
                    "damage is real" if p >= 0.8 else "mostly numerical artefact" if p <= 0.2 else "mixed")
    res["seconds_per_run"] = rows.groupby(["scenario", "rung"])["secs"].first().describe().round(1).to_dict()
    json.dump(res, open(os.path.join(out, "stage_a.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
