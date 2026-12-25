"""Build features for every (scenario, area) and compare the methods
fixed before the run. Writes results/ctown/metrics.json and report tables."""
import json
import os
import sys
import warnings

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402

from otc.cases import load_case  # noqa: E402
from otc.coupling import remove_pipes  # noqa: E402
from otc.features import FeatureBuilder  # noqa: E402
from otc.logic import parse_threshold_logic  # noqa: E402
from otc.plant import plc_of  # noqa: E402

NETWORK_DIR = os.path.join(ROOT, "results", "ctown")
HORIZON_H = 48
SEED = 0
N_BOOT = 1000
OUT = None   # --labels=<dir>: read labels.csv from <dir> and write outputs there; network inputs stay in the network folder


def build_table():
    net = os.path.join(NETWORK_DIR, "network.json")
    nj = json.load(open(net, encoding="utf-8")) if os.path.exists(net) else {}
    wn, plcs, areas, _ = load_case(nj.get("case", "ctown"))
    wn = remove_pipes(wn, nj.get("removed_pipes", []))
    flow = pd.read_pickle(os.path.join(NETWORK_DIR, "baseline_flow.pkl"))
    level = pd.read_pickle(os.path.join(NETWORK_DIR, "baseline_level.pkl"))
    exp = pd.read_pickle(os.path.join(NETWORK_DIR, "expected_demand.pkl"))

    def level_at(tank, t_s):
        i = level.index.get_indexer([t_s], method="nearest")[0]
        return float(level[tank].iloc[i])

    fb = FeatureBuilder(wn, parse_threshold_logic(wn), plc_of(plcs), areas,
                        flow.mean(), flow.abs().max(), level_at, exp.mean(), HORIZON_H)
    meta = json.load(open(os.path.join(NETWORK_DIR, "scenarios.json"), encoding="utf-8"))
    labels = pd.read_csv(os.path.join(OUT or NETWORK_DIR, "labels.csv"))
    rows = []
    for m in meta:
        for r in fb.scenario_features(m["actuators"], m["kind"], m["start_h"]):
            rows.append({"scenario": m["id"], "change_id": m["change_id"],
                         "plc_group": m["plc_group"], "kind": m["kind"],
                         "actuators": "+".join(m["actuators"]),
                         "loss_eur": m["loss_eur"], **r})
    if "unbalanced" not in labels:
        labels["unbalanced"] = 0
    X = pd.DataFrame(rows).merge(labels[["scenario", "area", "affected", "tth_min", "unbalanced"]],
                                 on=["scenario", "area"])
    return X, fb


def feature_sets(cols):
    loc = [c for c in cols if c.startswith("l_")]
    return {
        "local": loc,
        "graph": loc + ["f_reach", "f_static"],
        "graph_dyn": loc + ["f_reach", "f_static", "g_share", "g_redundancy", "g_buffer_h", "g_m4a"],
    }


def rf():
    return RandomForestClassifier(n_estimators=400, min_samples_leaf=2, class_weight="balanced",
                                  random_state=SEED, n_jobs=2)   # 7.4 GB laptop; result does not depend on n_jobs


def oof_predict(X, feats, splits):
    p = np.full(len(X), np.nan)
    for tr, te in splits:
        y = X["affected"].values[tr]
        if y.min() == y.max():
            p[te] = y[0]
            continue
        m = rf().fit(X[feats].values[tr], y)
        p[te] = m.predict_proba(X[feats].values[te])[:, 1]
    return p


def scores(X, splits):
    out = {"reach": X["f_reach"].values, "static_v2": X["f_static"].values,
           "graph_dyn_rule": X["g_m4a"].values}
    for name, feats in feature_sets(X.columns).items():
        out[name] = oof_predict(X, feats, splits)
    return out


def metric_block(X, s, mask=None):
    mask = np.ones(len(X), bool) if mask is None else mask
    y = X["affected"].values[mask]
    res = {}
    for k, v in s.items():
        v = v[mask]
        ok = ~np.isnan(v)
        auc = roc_auc_score(y[ok], v[ok]) if len(set(y[ok])) > 1 else np.nan
        ap = average_precision_score(y[ok], v[ok]) if y[ok].sum() else np.nan
        sc = pd.DataFrame({"s": X["scenario"].values[mask][ok], "v": v[ok],
                           "loss": X["loss_eur"].values[mask][ok]}).groupby("s").agg(
            v=("v", "sum"), loss=("loss", "first"))
        rho = spearmanr(sc["v"], sc["loss"]).correlation
        res[k] = {"auc": round(float(auc), 3), "ap": round(float(ap), 3), "spearman_loss": round(float(rho), 3)}
    return res


def boot_diff(X, s, a, b, mask=None, n=N_BOOT):
    """Scenario-cluster bootstrap of AP(a) - AP(b)."""
    mask = np.ones(len(X), bool) if mask is None else mask
    df = pd.DataFrame({"s": X["scenario"].values[mask], "y": X["affected"].values[mask],
                       "a": s[a][mask], "b": s[b][mask]})
    groups = {k: g.index.values for k, g in df.groupby("s")}
    keys = np.array(list(groups))
    rng = np.random.default_rng(SEED)
    d = []
    for _ in range(n):
        idx = np.concatenate([groups[k] for k in rng.choice(keys, len(keys))])
        y = df["y"].values[idx]
        if y.sum() == 0 or y.sum() == len(y):
            continue
        d.append(average_precision_score(y, df["a"].values[idx]) -
                 average_precision_score(y, df["b"].values[idx]))
    d = np.array(d)
    return {"mean": round(float(d.mean()), 3), "lo": round(float(np.percentile(d, 2.5)), 3),
            "hi": round(float(np.percentile(d, 97.5)), 3)}


def emergent_mask(X):
    """Pairs that are harmless alone but harmful together (per area)."""
    single = X[(X["change_id"].str.count(r"\+") == 0) & (X["kind"] == "forced_closed")
               & ~X["change_id"].str.startswith("PLC")]
    hit = single.groupby(["actuators", "area"])["affected"].max().to_dict()
    m = np.zeros(len(X), bool)
    for i, r in enumerate(X.itertuples()):
        acts = r.actuators.split("+")
        if len(acts) == 2 and "PLC" not in r.change_id.split("|")[0]:
            alone = max(hit.get((a, r.area), 0) for a in acts)
            m[i] = (alone == 0) and r.affected == 1
    return m


def recall_at_best_f1(X, s, mask):
    y = X["affected"].values
    out = {}
    for k, v in s.items():
        cands = np.unique(np.round(v[~np.isnan(v)], 4))
        best_t, best = 0.5, -1
        for t in cands:
            f = f1_score(y, v >= t)
            if f > best:
                best, best_t = f, t
        out[k] = {"f1_best": round(float(best), 3),
                  "emergent_recall": round(float((v[mask] >= best_t).mean()), 3) if mask.any() else None}
    return out


def main():
    global NETWORK_DIR, OUT
    argv = [a for a in sys.argv[1:] if not a.startswith("--")]
    excl = "--exclude-unbalanced" in sys.argv   # sensitivity analysis
    if argv:                       # e.g. results/coupling/c033
        NETWORK_DIR = os.path.join(ROOT, argv[0])
    lab = [a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--labels=")]
    OUT = os.path.join(ROOT, lab[0]) if lab else None
    drop = [a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--drop-area=")]   # sensitivity analysis
    sfx = ("_excl_unbal" if excl else "") + "".join(f"_no_{d}" for d in drop)
    X, fb = build_table()
    if excl:
        X = X[X.groupby("scenario")["unbalanced"].transform("max") == 0].reset_index(drop=True)
    if drop:
        if not set(drop) <= set(X["area"]):
            sys.exit(f"unknown area in {drop}")
        X = X[~X["area"].isin(drop)].reset_index(drop=True)
    X.to_csv(os.path.join(OUT or NETWORK_DIR, f"features{sfx}.csv"), index=False)
    n_sc = X["scenario"].nunique()
    print(f"{len(X)} rows, {n_sc} scenarios, positives {int(X['affected'].sum())}")

    gkf = list(GroupKFold(n_splits=5).split(X, groups=X["change_id"]))
    plc_list = sorted({p for g in X["plc_group"] for p in g.split("+")})
    lopo = []
    for p in plc_list:
        acts_p = [a for a, q in fb.plc_of.items() if q == p]
        te = X["actuators"].apply(lambda s: any(a in s.split("+") for a in acts_p)).values
        lopo.append((np.where(~te)[0], np.where(te)[0]))
    # leave-one-PLC-out: each scenario may be tested several times (multi-PLC); keep first
    # prediction from the fold where it is test and its *other* PLCs are in train only if
    # they don't overlap -- simpler and conservative: use folds in order, overwrite never.
    res = {}
    for split_name, splits in (("grouped_cv", gkf), ("leave_plc_out", lopo)):
        if split_name == "leave_plc_out":
            # multi-PLC scenarios appear in several test folds; predict each fold separately
            # and average, so no scenario is ever in its own training set.
            s_acc = {}
            for tr, te in splits:
                sc = scores(X, [(tr, te)])
                for k, v in sc.items():
                    s_acc.setdefault(k, []).append(np.where(np.isin(np.arange(len(X)), te), v, np.nan))
            s = {k: np.nanmean(np.vstack(v), axis=0) for k, v in s_acc.items()}
        else:
            s = scores(X, splits)
        em = emergent_mask(X)
        res[split_name] = {
            "metrics": metric_block(X, s),
            "f1_emergent": recall_at_best_f1(X, s, em),
            "n_emergent_pairs": int(em.sum()),
            "delta_ap": {f"graph_dyn-{b}": boot_diff(X, s, "graph_dyn", b)
                         for b in ("local", "graph", "reach", "static_v2")},
        }
        X[f"p_{split_name}_graph_dyn"] = s["graph_dyn"]
        X[f"p_{split_name}_local"] = s["local"]
    # time-to-hazard: does the buffer feature order hazard times among true positives?
    pos = X[X["affected"] == 1]
    res["tth"] = {
        "n": int(len(pos)),
        "spearman_buffer_vs_tth": round(float(spearmanr(pos["g_buffer_h"], pos["tth_min"]).correlation), 3),
        "spearman_tankvol_vs_tth": round(float(spearmanr(pos["l_tank_vol"], pos["tth_min"]).correlation), 3),
    }
    res["n_scenarios"], res["n_positive_pairs"] = int(n_sc), int(X["affected"].sum())
    res["n_unbalanced_scenarios"] = int(X.groupby("scenario")["unbalanced"].max().sum())
    X.to_csv(os.path.join(OUT or NETWORK_DIR, f"features_with_preds{sfx}.csv"), index=False)
    with open(os.path.join(OUT or NETWORK_DIR, f"metrics{sfx}.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    for sp in ("grouped_cv", "leave_plc_out"):
        print(f"\n== {sp} ==  (emergent positive pairs: {res[sp]['n_emergent_pairs']})")
        t = pd.DataFrame(res[sp]["metrics"]).T.join(pd.DataFrame(res[sp]["f1_emergent"]).T)
        print(t.to_string())
        for k, v in res[sp]["delta_ap"].items():
            print(f"  dAP {k}: {v['mean']:+.3f}  [{v['lo']:+.3f}, {v['hi']:+.3f}]")
    print("\ntth:", res["tth"])


if __name__ == "__main__":
    main()
