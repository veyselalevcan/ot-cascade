"""Repeat the training with ten random seeds.

  python analysis/ten_seeds.py ctown [last_seed]   -> results/ten_seeds/<case>.json and predictions
  python analysis/ten_seeds.py --summary           table and verdicts

Only the forest's random state changes; the bootstrap keeps seed 0. Saved per seed, so a stopped run resumes.
"""
import json
import os
import sys
import time

import numpy as np
from sklearn.metrics import average_precision_score as ap

import evaluate_feature_sets
import harm_definition_eval as r
from otc.cases import load_case
from otc.plant import plc_of

evaluate_feature_sets.round = lambda v, n: round(v, 6)     # keep bounds near zero readable
OUT = os.path.join(r.ROOT, "results", "ten_seeds")
NEW = os.path.join(r.ROOT, "results", "ctown_resolved")
SEEDS = range(10)
GAINS = {"over_local": "local", "over_graph": "graph", "over_rule": "rule"}


def use_new_ctown():
    """C-Town labels after the solver check, if it changed them."""
    if os.path.exists(os.path.join(NEW, "features.csv")):
        old = r.res_dir
        r.STORED["ctown"] = "ctown_resolved"
        r.res_dir = lambda case: NEW if case == "ctown" else old(case)


def reference(case, ver):
    with open(os.path.join(r.res_dir(case), "eval.json"), encoding="utf-8") as f:
        return json.load(f)[f"90/5|{ver}"]


def run(case, last):
    use_new_ctown()
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"{case}.json")
    res = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {}
    X0 = r.load(case)
    owner = plc_of(load_case(case)[1])
    for seed in range(last + 1):
        for ver in r.VERSIONS:
            key = f"{seed}|{ver}"
            if key in res:
                continue
            t0 = time.time()
            X = r.version(X0, ver)
            X["affected"] = (X["share90"] >= 0.05).astype(int)
            y = X["affected"].values
            evaluate_feature_sets.SEED = seed
            p = r.predict(X, r.folds(X, owner))
            evaluate_feature_sets.SEED = 0
            p["rule"] = X["g_m4a"].values
            row = {"pairs": len(X), "harmed": int(y.sum()), "ap": {k: float(ap(y, v)) for k, v in p.items()}}
            for unit in ("scenario", "plc_group"):
                Z = X.assign(scenario=X[unit])
                row[unit] = {k: evaluate_feature_sets.boot_diff(Z, p, "graph_dyn", b) for k, b in GAINS.items()}
            if seed == 0:       # the published run must come out again
                ref = reference(case, ver)
                for k in r.MODELS:
                    assert round(row["ap"][k], 3) == ref[f"ap_{k}"], (case, ver, k, row["ap"][k], ref[f"ap_{k}"])
                for k, c in (("over_local", "A"), ("over_graph", "B")):
                    for q, v in ref[c].items():
                        assert abs(row["scenario"][k][q] - v) < 0.00051, (case, ver, k, q)
            row["secs"] = round(time.time() - t0, 1)
            np.savez_compressed(os.path.join(OUT, f"preds_{case}_{seed}_{ver}.npz"), y=y,
                                **{k: v.astype("float32") for k, v in p.items()})
            res[key] = row
            with open(path + ".tmp", "w", encoding="utf-8") as f:
                json.dump(res, f, indent=1)
            os.replace(path + ".tmp", path)
            print(f"[{case}] {key}: " + ", ".join(
                f"{k} {v['mean']:+.3f} [{v['lo']:+.3f}, {v['hi']:+.3f}]" for k, v in row["scenario"].items())
                + f" ({row['secs']} s)", flush=True)
    print(f"[{case}] complete: {len(res)} rows", flush=True)


def verdict(rows):
    lo, mean = [x["lo"] > 0 for x in rows], [x["mean"] > 0 for x in rows]
    if all(lo):
        return "Stable"
    return "Mostly stable" if all(mean) and sum(lo) >= 5 else "Depends on the seed"


def summary():
    rank = ["Depends on the seed", "Mostly stable", "Stable"]
    out = {}
    for case in ("ctown", "net6", "richmond"):
        res = json.load(open(os.path.join(OUT, f"{case}.json"), encoding="utf-8"))
        assert len(res) == len(SEEDS) * 2, f"{case} is incomplete"
        o = out[case] = {"ap": {}, "gains": {}, "verdict": {}}
        for ver in r.VERSIONS:
            rows = [res[f"{s}|{ver}"] for s in SEEDS]
            for k in r.MODELS:
                v = [x["ap"][k] for x in rows]
                o["ap"][f"{k}|{ver}"] = [float(np.mean(v)), min(v), max(v)]
            for unit in ("scenario", "plc_group"):
                for k in GAINS:
                    g = [x[unit][k] for x in rows]
                    m = [x["mean"] for x in g]
                    o["gains"][f"{k}|{ver}|{unit}"] = {
                        "mean": float(np.mean(m)), "min": min(m), "max": max(m), "lowest_lo": min(x["lo"] for x in g),
                        "seeds_above_zero": sum(x["lo"] > 0 for x in g)}
        for k in GAINS:
            o["verdict"][k] = min((verdict([res[f"{s}|{v}"]["scenario"][k] for s in SEEDS]) for v in r.VERSIONS),
                                  key=rank.index)
        print(f"\n== {case}  {o['verdict']}")
        for k, v in o["ap"].items():
            print(f"  AP {k:26s} {v[0]:.3f} ({v[1]:.3f} to {v[2]:.3f})")
        for k, v in o["gains"].items():
            print(f"  {k:38s} {v['mean']:+.3f} ({v['min']:+.3f} to {v['max']:+.3f}), lowest bound "
                  f"{v['lowest_lo']:+.4f}, above zero {v['seeds_above_zero']}/10")
    with open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    if sys.argv[1] == "--summary":
        summary()
    else:
        run(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else max(SEEDS))
