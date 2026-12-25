"""Final Net6 labels: first-run labels with the converged scenarios replaced by their re-solved labels.

  python analysis/net6_resolve_labels.py      -> results/net6_resolved/labels.csv
Converged scenarios take 'affected' and 'tth_min' from the first rung without an unbalanced warning and are
marked unbalanced=0; scenarios that never converged keep their first-run labels and unbalanced=1. Only the columns
evaluate_feature_sets reads are replaced; unmet_m3 and customer_h stay as in the first run.
"""
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESOLVED = os.path.join(ROOT, "results", "net6_resolved")

rows = pd.read_csv(os.path.join(RESOLVED, "rows.csv"))
unb = rows[(rows["group"] == "unbalanced") & (rows["unbalanced"] == 0)]
first = unb.groupby("scenario")["rung"].min().rename("use_rung")
new = unb.join(first, on="scenario")
new = new[new["rung"] == new["use_rung"]][["scenario", "area", "affected", "tth_min"]]

lab = pd.read_csv(os.path.join(ROOT, "results", "net6_first_run", "labels.csv"))
key = ["scenario", "area"]
lab = lab.merge(new, on=key, how="left", suffixes=("", "_new"))
hit = lab["affected_new"].notna()
lab.loc[hit, "affected"] = lab.loc[hit, "affected_new"].astype(int)
lab.loc[hit, "tth_min"] = lab.loc[hit, "tth_min_new"]
lab.loc[hit, "unbalanced"] = 0
lab = lab.drop(columns=["affected_new", "tth_min_new"])
lab["affected"] = lab["affected"].astype(int)
lab.to_csv(os.path.join(RESOLVED, "labels.csv"), index=False)
sc = lab.groupby("scenario")["unbalanced"].max()
print(f"replaced {hit.sum()} pairs in {new['scenario'].nunique()} scenarios; "
      f"positives {int(lab['affected'].sum())} (first run 281); still unbalanced scenarios {int(sc.sum())}; "
      f"positives without them {int(lab[lab['scenario'].map(sc) == 0]['affected'].sum())}")
