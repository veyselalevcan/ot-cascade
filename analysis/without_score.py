"""Graph + dynamics trained without the rule-based score.

  python analysis/without_score.py ctown 0                 trial: one seed
  python analysis/without_score.py ctown,richmond,net6     all ten seeds
  python analysis/without_score.py --summary               verdicts, one-PLC and two-PLC scenarios

Only the new feature set is trained. Local, graph, full and score predictions are read from results/ten_seeds.
Saved per seed in results/without_score, so a stopped run resumes.
"""
import json
import os
import sys
import time

import numpy as np
from sklearn.metrics import average_precision_score as ap

import evaluate_feature_sets
import harm_definition_eval as r
import ten_seeds as s
from otc.cases import load_case
from otc.plant import plc_of
from single_plc import draws, weighted_ap

OUT = os.path.join(r.ROOT, "results", "without_score")
STORED = ("local", "graph", "graph_dyn", "rule")
GAINS = {"A_over_local": ("new", "local"), "B_over_graph": ("new", "graph"),
         "C_full_over_new": ("graph_dyn", "new"), "D_over_score": ("new", "rule")}
RANK = ["Depends on the seed", "Mostly stable", "Stable"]


def train(X, feats, splits, seed):
    evaluate_feature_sets.SEED = seed
    acc = [evaluate_feature_sets.oof_predict(X, feats, [f]) for f in splits.values()]
    evaluate_feature_sets.SEED = 0
    return np.nanmean(np.vstack(acc), axis=0).astype("float32")


def boot_gains(units, y, p):
    """Same samples and values as evaluate_feature_sets.boot_diff, computed for all gains at once with row weights."""
    keys, code = np.unique(units, return_inverse=True)
    rng = np.random.default_rng(0)
    diff = {k: [] for k in GAINS}
    for _ in range(evaluate_feature_sets.N_BOOT // 100):       # blocks of 100 samples keep memory small
        w = np.stack([np.bincount(rng.choice(len(keys), len(keys)), minlength=len(keys))
                      for _ in range(100)])[:, code].astype(float)
        harmed = (w * y).sum(axis=1)
        w = w[(harmed > 0) & (harmed < w.sum(axis=1))]
        if len(w):
            boot = {k: weighted_ap(y, v, w) for k, v in p.items()}
            for k, (a, b) in GAINS.items():
                diff[k].append(boot[a] - boot[b])
    out = {}
    for k, d in diff.items():
        d = np.concatenate(d)
        out[k] = {"mean": round(float(d.mean()), 6), "lo": round(float(np.percentile(d, 2.5)), 6),
                  "hi": round(float(np.percentile(d, 97.5)), 6)}
    return out


def stored(case, seed, ver, y):
    with np.load(os.path.join(s.OUT, f"preds_{case}_{seed}_{ver}.npz")) as f:
        assert (f["y"] == y).all(), ("labels differ", case, seed, ver)
        return {k: f[k] for k in STORED}


def data(case, ver):
    X = r.version(r.load(case), ver)
    X["affected"] = (X["share90"] >= 0.05).astype(int)
    return X, X["affected"].values


def run(case, last):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"{case}.json")
    res = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {}
    owner = plc_of(load_case(case)[1])
    for ver in r.VERSIONS:
        X, y = data(case, ver)
        full = evaluate_feature_sets.feature_sets(X.columns)["graph_dyn"]
        feats = [c for c in full if c != "g_m4a"]
        assert len(feats) == len(full) - 1 and set(full) - set(feats) == {"g_m4a"}
        splits = r.folds(X, owner)
        for seed in range(last + 1):
            key = f"{seed}|{ver}"
            if key in res:
                continue
            p = stored(case, seed, ver, y)
            if case == "ctown" and seed == 0:       # code, data and libraries unchanged
                again = train(X, full, splits, 0)
                assert np.array_equal(again, p["graph_dyn"]), ("stored run not reproduced", ver,
                                                               float(np.abs(again - p["graph_dyn"]).max()))
                print(f"[ctown] {ver}: stored full model reproduced exactly", flush=True)
            t0 = time.time()
            p["new"] = train(X, feats, splits, seed)
            t1 = time.time()
            row = {"pairs": len(X), "harmed": int(y.sum()), "ap": {k: float(ap(y, v)) for k, v in p.items()}}
            for unit in ("scenario", "plc_group"):
                row[unit] = boot_gains(X[unit].astype(str).to_numpy(dtype=str), y, p)
            row["secs"] = [round(t1 - t0, 1), round(time.time() - t1, 1)]
            np.savez_compressed(os.path.join(OUT, f"preds_{case}_{seed}_{ver}.npz"), y=y, new=p["new"])
            res[key] = row
            with open(path + ".tmp", "w", encoding="utf-8") as f:
                json.dump(res, f, indent=1)
            os.replace(path + ".tmp", path)
            print(f"[{case}] {key}: AP {row['ap']['new']:.3f}; " + ", ".join(
                f"{k} {v['mean']:+.3f} [{v['lo']:+.3f}, {v['hi']:+.3f}]" for k, v in row["scenario"].items())
                + f" ({row['secs']} s)", flush=True)
    print(f"[{case}] complete: {len(res)} rows", flush=True)


def subsets(case, ver):
    """One-PLC and two-PLC scenarios, scenario bootstrap, all ten seeds."""
    X, y = data(case, ver)
    n = X["plc_group"].astype(str).str.count(r"\+").values + 1
    out = {}
    for k in (1, 2):
        m = n == k
        w = draws(X["scenario"][m].astype(str).to_numpy(dtype=str))
        harmed = (w * y[m]).sum(axis=1)
        w = w[(harmed > 0) & (harmed < w.sum(axis=1))]
        rows = {g: [] for g in GAINS}
        aps = []
        for seed in s.SEEDS:
            p = stored(case, seed, ver, y)
            with np.load(os.path.join(OUT, f"preds_{case}_{seed}_{ver}.npz")) as f:
                assert (f["y"] == y).all()
                p["new"] = f["new"]
            boot = {a: weighted_ap(y[m], v[m], w) for a, v in p.items()}
            aps.append(float(ap(y[m], p["new"][m])))
            for g, (a, b) in GAINS.items():
                d = boot[a] - boot[b]
                rows[g].append([float(d.mean()), *map(float, np.percentile(d, [2.5, 97.5]))])
        out[k] = {"harmed": int(y[m].sum()), "ap_new": float(np.mean(aps)),
                  "gains": {g: {"mean": float(np.mean([x[0] for x in v])), "above_zero": sum(x[1] > 0 for x in v),
                                "seeds": v} for g, v in rows.items()}}
    return out


def summary():
    with open(os.path.join(s.OUT, "summary.json"), encoding="utf-8") as f:
        full_runs = json.load(f)
    out = {}
    for case in ("ctown", "net6", "richmond"):
        with open(os.path.join(OUT, f"{case}.json"), encoding="utf-8") as f:
            res = json.load(f)
        assert len(res) == len(s.SEEDS) * 2, f"{case} is incomplete"
        o = out[case] = {"ap": {}, "gains": {}, "verdict": {}, "retained": {}, "subsets": {}}
        for ver in r.VERSIONS:
            rows = [res[f"{i}|{ver}"] for i in s.SEEDS]
            for k in ("new", *STORED):
                v = [x["ap"][k] for x in rows]
                o["ap"][f"{k}|{ver}"] = [float(np.mean(v)), min(v), max(v)]
            for unit in ("scenario", "plc_group"):
                for k in GAINS:
                    g = [x[unit][k] for x in rows]
                    m = [x["mean"] for x in g]
                    o["gains"][f"{k}|{ver}|{unit}"] = {
                        "mean": float(np.mean(m)), "min": min(m), "max": max(m), "lowest_lo": min(x["lo"] for x in g),
                        "seeds_above_zero": sum(x["lo"] > 0 for x in g)}
            for k, old in (("A_over_local", "over_local"), ("B_over_graph", "over_graph")):
                o["retained"][f"{k}|{ver}"] = (o["gains"][f"{k}|{ver}|scenario"]["mean"]
                                               / full_runs[case]["gains"][f"{old}|{ver}|scenario"]["mean"])
            o["subsets"][ver] = subsets(case, ver)
        for k in GAINS:
            o["verdict"][k] = min((s.verdict([res[f"{i}|{v}"]["scenario"][k] for i in s.SEEDS]) for v in r.VERSIONS),
                                  key=RANK.index)
        print(f"\n== {case}  {o['verdict']}\n   full model: {full_runs[case]['verdict']}")
        print("   retained", {k: round(v, 3) for k, v in o["retained"].items()})
        for k, v in o["ap"].items():
            print(f"  AP {k:26s} {v[0]:.3f} ({v[1]:.3f} to {v[2]:.3f})")
        for k, v in o["gains"].items():
            print(f"  {k:42s} {v['mean']:+.3f} ({v['min']:+.3f} to {v['max']:+.3f}), lowest bound "
                  f"{v['lowest_lo']:+.4f}, above zero {v['seeds_above_zero']}/10")
        for ver, d in o["subsets"].items():
            for k, v in d.items():
                print(f"  {k} PLC {ver}: harmed {v['harmed']}, AP {v['ap_new']:.3f}; " + "; ".join(
                    f"{g} {x['mean']:+.3f} {x['above_zero']}/10" for g, x in v["gains"].items()))
    with open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    s.use_new_ctown()
    if sys.argv[1] == "--summary":
        summary()
    else:
        for c in sys.argv[1].split(","):
            run(c, int(sys.argv[2]) if len(sys.argv) > 2 else max(s.SEEDS))
