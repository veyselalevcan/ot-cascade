"""Scenarios with one PLC and with two PLCs, for the ten training seeds.

  python analysis/single_plc.py   -> results/ten_seeds/single_plc.json

A two-PLC scenario tested under one PLC may have other changes to its second PLC in training.
Scenarios with one PLC have no such overlap. This analysis was chosen after the main results
were known. It reads the stored predictions only; nothing is trained.
"""
import json
import os

import numpy as np
from sklearn.metrics import average_precision_score

import harm_definition_eval as r
import ten_seeds as s

MODELS = ("local", "graph", "graph_dyn", "rule")
SEEDS = range(10)
N_BOOT = 1000


def draws(units):
    """Row weights of the bootstrap samples: how often each row's unit was drawn."""
    keys, code = np.unique(units, return_inverse=True)
    rng = np.random.default_rng(0)
    pick = rng.integers(0, len(keys), (N_BOOT, len(keys)))
    return np.stack([np.bincount(p, minlength=len(keys)) for p in pick])[:, code].astype(float)


def weighted_ap(y, score, w):
    """Average precision of every bootstrap sample (rows of w), ties handled as in scikit-learn."""
    order = np.argsort(-score, kind="stable")
    last = np.r_[np.diff(score[order]) != 0, True]
    w = w[:, order]
    tp = np.cumsum(w * y[order], axis=1)[:, last]
    total = np.cumsum(w, axis=1)[:, last]
    step = np.diff(tp, axis=1, prepend=0)
    return (step * tp / np.maximum(total, 1)).sum(axis=1) / tp[:, -1]


def analyse(X, y, preds):
    out = {"scenarios": int(X["scenario"].nunique()), "pairs": len(X), "harmed": int(y.sum()),
           "base_rate": float(y.mean()), "plc_groups_with_harm": int(X["plc_group"][y > 0].nunique()),
           "ap": {}, "gains": {}}
    for k in MODELS:
        v = [average_precision_score(y, p[k]) for p in preds]
        out["ap"][k] = {"seed0": v[0], "mean": float(np.mean(v)), "min": min(v), "max": max(v)}
    units = {"scenario": X["scenario"], "change": X["scenario"].str.replace(r"@.*$", "", regex=True),
             "plc_group": X["plc_group"]}
    for unit, col in units.items():
        w = draws(col.astype(str).to_numpy(dtype=str))
        harmed = (w * y).sum(axis=1)
        w = w[(harmed > 0) & (harmed < w.sum(axis=1))]
        rows = {k: [] for k in ("local", "graph", "rule")}
        for i, p in enumerate(preds):
            boot = {k: weighted_ap(y, p[k], w) for k in MODELS}
            if i == 0:          # the fast formula must agree with scikit-learn
                for j in range(3):
                    ref = average_precision_score(y, p["graph_dyn"], sample_weight=w[j])
                    assert abs(ref - boot["graph_dyn"][j]) < 1e-9
            for k in rows:
                d = boot["graph_dyn"] - boot[k]
                rows[k].append([float(d.mean()), *map(float, np.percentile(d, [2.5, 97.5]))])
        out["gains"][unit] = {
            "units": int(col.nunique()), "valid_samples": len(w),
            **{f"over_{k}": {"seeds": v, "above_zero": sum(x[1] > 0 for x in v)} for k, v in rows.items()}}
    return out


def main():
    s.use_new_ctown()
    res = {}
    for case in ("ctown", "net6", "richmond"):
        try:
            X0 = r.load(case)
        except FileNotFoundError as e:
            print(f"\n== {case}: skipped, {e.filename} not found")
            continue
        for ver in r.VERSIONS:
            X = r.version(X0, ver).reset_index(drop=True)
            y = (X["share90"] >= 0.05).astype(int).values
            plcs = X["plc_group"].astype(str).str.count(r"\+").values + 1
            assert set(plcs) == {1, 2}
            preds = []
            for seed in SEEDS:
                with np.load(os.path.join(s.OUT, f"preds_{case}_{seed}_{ver}.npz")) as f:
                    assert (f["y"] == y).all(), (case, ver, seed)
                    preds.append({k: f[k] for k in MODELS})
            print(f"\n== {case} {ver}: two-PLC share of harmed pairs {y[plcs == 2].sum() / y.sum():.3f}")
            for n in (1, 2):
                m = plcs == n
                o = res[f"{case}|{ver}|{n}"] = analyse(X[m], y[m], [{k: p[k][m] for k in MODELS} for p in preds])
                print(f" {n} PLC: {o['scenarios']} scenarios, {o['harmed']} harmed, rate {o['base_rate']:.3f}, "
                      f"{o['plc_groups_with_harm']} groups with harm; AP "
                      + ", ".join(f"{k} {v['mean']:.3f}" for k, v in o["ap"].items()), flush=True)
                for unit, g in o["gains"].items():
                    print(f"   {unit} ({g['units']}, {g['valid_samples']} samples): " + "; ".join(
                        f"{k} {np.mean([x[0] for x in g[k]['seeds']]):+.3f}, lower "
                        f"{min(x[1] for x in g[k]['seeds']):+.3f}, {g[k]['above_zero']}/10"
                        for k in ("over_local", "over_graph", "over_rule")), flush=True)
    path = os.path.join(s.OUT, "single_plc.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print("\nwritten", path)


if __name__ == "__main__":
    main()
