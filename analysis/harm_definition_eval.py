"""Model evaluation under nine definitions of harm.

  python analysis/harm_definition_eval.py --test              decision rule and label checks, no training
  python analysis/harm_definition_eval.py --case ctown        -> results/harm_definitions_ctown/eval.json, preds_<cell>_<version>.npz
  python analysis/harm_definition_eval.py --verdict           verdict per network and contrast from the eval.json files

Features are the stored ones, since they do not use the harm label. Model, seed, split and bootstrap come from
evaluate_feature_sets.py. The reference cell runs first in both versions; if it misses the published values, nothing else is
trained. Each finished cell is saved, so a stopped run resumes.
"""
import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "analysis"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import average_precision_score  # noqa: E402

from evaluate_feature_sets import boot_diff, feature_sets, oof_predict  # noqa: E402
from otc.cases import load_case  # noqa: E402
from otc.plant import plc_of  # noqa: E402

STORED = {"ctown": "ctown", "net6": "net6_resolved", "richmond": "richmond_labels"}
VERSIONS = ("all", "without_flagged")
REF = (90, 5)
CELLS = [REF] + [(q, s) for q in (80, 90, 95) for s in (5, 10, 20) if (q, s) != REF]
MODELS = ("local", "graph", "graph_dyn")
MIN_PAIRS, MIN_PLCS, MIN_CELLS = 30, 3, 4
RANK = ["Depends on the definition", "Mostly stable", "Stable"]   # weakest first


def res_dir(case):
    return os.path.join(ROOT, "results", f"harm_definitions_{case}")


def load(case):
    X = pd.read_csv(os.path.join(ROOT, "results", STORED[case], "features.csv"), float_precision="round_trip")
    S = pd.read_csv(os.path.join(res_dir(case), "shares.csv"), float_precision="round_trip")
    old_flag = X["unbalanced"].values if "unbalanced" in X else None
    X = X.drop(columns=["unbalanced"], errors="ignore").rename(columns={"affected": "stored"})
    n = len(X)
    X = X.merge(S[["scenario", "area", "share80", "share90", "share95", "unbalanced"]],
                on=["scenario", "area"], how="left", validate="one_to_one")
    assert len(X) == n == len(S) and X["share90"].notna().all()
    assert ((X["share90"] >= 0.05).astype(int) == X["stored"]).all(), "reference labels differ"
    if old_flag is not None:
        assert (X["unbalanced"].values == old_flag).all(), "solver flags differ from the stored ones"
    return X


def version(X, name):
    if name == "all":
        return X.copy()
    return X[X.groupby("scenario")["unbalanced"].transform("max") == 0].reset_index(drop=True)


def folds(X, owner):
    """Leave-one-PLC-out, as in evaluate_feature_sets: test rows are all scenarios that touch the PLC."""
    acts = X["actuators"].str.split("+")
    out = {}
    for p in sorted({p for g in X["plc_group"] for p in g.split("+")}):
        te = acts.apply(lambda s: any(owner.get(a) == p for a in s)).values
        out[p] = (np.where(~te)[0], np.where(te)[0])
    return out


def predict(X, splits):
    out = {}
    for name, feats in feature_sets(X.columns).items():
        acc = [oof_predict(X, feats, [f]) for f in splits.values()]
        out[name] = np.nanmean(np.vstack(acc), axis=0)
    return out


def published(case, ver):
    name = "metrics.json" if ver == "all" else "metrics_excl_unbal.json"
    if case == "ctown" and ver != "all":
        return None                      # not available for this version
    m = json.load(open(os.path.join(ROOT, "results", STORED[case], name), encoding="utf-8"))["leave_plc_out"]
    return {**{f"ap_{k}": m["metrics"][k]["ap"] for k in MODELS},
            "A": m["delta_ap"]["graph_dyn-local"], "B": m["delta_ap"]["graph_dyn-graph"]}


def run(case):
    X0 = load(case)
    owner = plc_of(load_case(case)[1])
    path = os.path.join(res_dir(case), "eval.json")
    res = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {}
    for q, s in CELLS:
        for ver in VERSIONS:
            key = f"{q}/{s}|{ver}"
            if key not in res:
                t0 = time.time()
                X = version(X0, ver)
                X["affected"] = (X[f"share{q}"] >= s / 100).astype(int)
                sp = folds(X, owner)
                y = X["affected"].values
                n_plc = sum(int(y[te].sum() > 0) for _, te in sp.values())
                r = {"scenarios": int(X["scenario"].nunique()), "pairs": len(X), "harmed": int(y.sum()),
                     "plcs_with_harm": n_plc, "usable": bool(y.sum() >= MIN_PAIRS and n_plc >= MIN_PLCS)}
                if r["usable"]:
                    p = predict(X, sp)
                    r.update({f"ap_{k}": round(float(average_precision_score(y, p[k])), 3) for k in MODELS})
                    r["A"] = boot_diff(X, p, "graph_dyn", "local")
                    r["B"] = boot_diff(X, p, "graph_dyn", "graph")
                    np.savez_compressed(os.path.join(res_dir(case), f"preds_{q}_{s}_{ver}.npz"),
                                        y=y, **{k: p[k].astype("float32") for k in MODELS})
                r["secs"] = round(time.time() - t0, 1)
                res[key] = r
                with open(path + ".tmp", "w", encoding="utf-8") as f:
                    json.dump(res, f, indent=1)
                os.replace(path + ".tmp", path)
            r = res[key]
            print(f"[{case}] {key}: harmed {r['harmed']}, PLCs {r['plcs_with_harm']}, "
                  + (f"AP {r['ap_local']}/{r['ap_graph']}/{r['ap_graph_dyn']} A {r['A']} B {r['B']}"
                     if r["usable"] else "NOT USABLE") + f" ({r['secs']} s)", flush=True)
            if (q, s) == REF:
                ref = published(case, ver)
                if ref is None:
                    print(f"[{case}] {key}: no published values to compare")
                    continue
                bad = {k: (r[k], v) for k, v in ref.items() if r[k] != v}
                if bad:
                    sys.exit(f"STOP: {case} {key} differs from the published values: {bad}")
                print(f"[{case}] {key}: matches the published values")
    print(f"[{case}] complete: {len(res)} cells", flush=True)


def verdict(cells, contrast):
    """cells: the eight new definitions of one version."""
    use = [c for c in cells if c["usable"]]
    if len(use) < MIN_CELLS:
        return "Not assessable"
    conf = [c[contrast]["lo"] > 0 for c in use]
    if all(conf):
        return "Stable"
    if all(c[contrast]["mean"] > 0 for c in use) and sum(conf) >= len(use) / 2:
        return "Mostly stable"
    return "Depends on the definition"


def weaker(vs):
    return "Not assessable" if "Not assessable" in vs else min(vs, key=RANK.index)


def verdicts():
    for case in STORED:
        res = json.load(open(os.path.join(res_dir(case), "eval.json"), encoding="utf-8"))
        assert len(res) == len(CELLS) * len(VERSIONS), f"{case} is incomplete"
        for c in "AB":
            vs = {v: verdict([res[f"{q}/{s}|{v}"] for q, s in CELLS if (q, s) != REF], c) for v in VERSIONS}
            open_ = [k for k, r in res.items() if r["usable"] and not k.startswith("90/5|") and r[c]["lo"] <= 0]
            print(f"{case} {c}: {weaker(list(vs.values()))}  {vs}  not confirmed: {open_ or 'none'}")


def test():
    def cell(mean, lo, usable=True):
        return {"usable": usable, "A": {"mean": mean, "lo": lo}} if usable else {"usable": False}
    yes, no, neg, out = cell(.1, .05), cell(.1, -.01), cell(-.1, -.2), cell(0, 0, False)
    assert verdict([yes] * 8, "A") == "Stable"
    assert verdict([yes] * 4 + [out] * 4, "A") == "Stable"
    assert verdict([yes] * 3 + [out] * 5, "A") == "Not assessable"
    assert verdict([yes] * 4 + [no] * 4, "A") == "Mostly stable"
    assert verdict([yes] * 3 + [no] * 5, "A") == "Depends on the definition"
    assert verdict([yes] * 7 + [neg], "A") == "Depends on the definition"
    assert verdict([yes] * 7 + [cell(.1, 0.0)], "A") == "Mostly stable"      # an interval touching zero is open
    assert weaker(["Stable", "Mostly stable"]) == "Mostly stable"
    assert weaker(["Stable", "Not assessable"]) == "Not assessable"
    for case in STORED:
        X = load(case)
        sp = folds(X, plc_of(load_case(case)[1]))
        assert all(len(np.intersect1d(X["scenario"].values[tr], X["scenario"].values[te])) == 0
                   for tr, te in sp.values())
        assert len(np.unique(np.concatenate([te for _, te in sp.values()]))) == len(X)
        flagged = X[X["unbalanced"] == 1]["scenario"].nunique()
        assert version(X, "without_flagged")["scenario"].nunique() == X["scenario"].nunique() - flagged
        print(f"{case}: {len(X)} pairs, {len(sp)} PLC folds, {flagged} flagged scenarios, labels and flags match")
    print("test passed")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", choices=sorted(STORED))
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--verdict", action="store_true")
    a = ap.parse_args()
    if a.test:
        test()
    elif a.verdict:
        verdicts()
    elif a.case:
        run(a.case)
    else:
        ap.error("give --test, --case or --verdict")
