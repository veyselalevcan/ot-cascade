"""Four added checks on the value of the graph and dynamics.

  python analysis/further_checks.py reproduce            gate: refit seed 0 and compare with the stored runs
  python analysis/further_checks.py trial                time and memory only, computes no gain
  python analysis/further_checks.py both net6,richmond   check 1: both PLCs unseen, and the refitted one-PLC-out models
  python analysis/further_checks.py boosting             check 2: second learning method
  python analysis/further_checks.py groups               check 3: dynamics per device group
  python analysis/further_checks.py runtime              check 4: simulation against prediction
  python analysis/further_checks.py summary              gains, intervals, verdicts and top ranks from the saved files

Predictions are saved per seed and version in results/further_checks, so a stopped run resumes.
"""
import json
import os
import sys
import time
from collections import defaultdict

os.environ.setdefault("OMP_NUM_THREADS", "2")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.metrics import average_precision_score as ap  # noqa: E402

import evaluate_feature_sets  # noqa: E402
import harm_definition_eval as r  # noqa: E402
import ten_seeds as s  # noqa: E402
from otc.cases import load_case  # noqa: E402
from otc.features import FeatureBuilder  # noqa: E402
from otc.logic import parse_threshold_logic  # noqa: E402
from otc.plant import plc_of  # noqa: E402
from single_plc import weighted_ap  # noqa: E402
from without_score import OUT as WITHOUT_SCORE_OUT, data  # noqa: E402

OUT = os.path.join(r.ROOT, "results", "further_checks")
CASES = ("ctown", "net6", "richmond")
INPUTS = {"ctown": "ctown", "net6": "net6_first_run", "richmond": "richmond_labels"}
BOTH_SEEDS = {"net6": range(5), "richmond": range(10)}
GAINS = {"graph_over_local": ("graph", "local"), "dyn_over_local": ("graph_dyn", "local"),
         "dyn_over_graph": ("graph_dyn", "graph")}
GROUP_COLS = [f"p{i}_{c}" for i in (1, 2) for c in ("share", "redundancy", "buffer_h")]
MISSING = (0.0, 10.0, 1e3)
RANK = ["Does not hold", "Mostly holds", "Holds"]


# ----- shared helpers -----
def out(*parts):
    return os.path.join(OUT, "_".join(str(p) for p in parts))


def dump(obj, path):
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)
    os.replace(path + ".tmp", path)


def save(path, **arrays):
    with open(path + ".tmp", "wb") as f:
        np.savez_compressed(f, **arrays)
    os.replace(path + ".tmp", path)


def read(path):
    with np.load(path) as f:
        return {k: f[k] for k in f.files}


def stored(case, seed, ver, y):
    p = read(os.path.join(s.OUT, f"preds_{case}_{seed}_{ver}.npz"))
    assert (p["y"] == y).all(), ("labels differ", case, seed, ver)
    return p


def text(col):
    return col.astype(str).to_numpy(dtype=str)


def n_plcs(X):
    return X["plc_group"].astype(str).str.count(r"\+").values + 1


def fit_predict(X, feats, splits, seed):
    evaluate_feature_sets.SEED = seed
    try:
        return evaluate_feature_sets.oof_predict(X, feats, splits)
    finally:
        evaluate_feature_sets.SEED = 0


def boot(units, y, scores, as_stored=False):
    """Bootstrap AP of every score on the same samples of whole units.

    as_stored: the draws of evaluate_feature_sets.boot_diff (main results); otherwise those of single_plc (subsets).
    """
    keys, code = np.unique(units, return_inverse=True)
    rng, n, k = np.random.default_rng(0), evaluate_feature_sets.N_BOOT, len(keys)
    picks = [rng.choice(k, k) for _ in range(n)] if as_stored else rng.integers(0, k, (n, k))
    acc = {m: [] for m in scores}
    for b in range(0, n, 100):                  # blocks of 100 samples keep memory small
        w = np.stack([np.bincount(q, minlength=k) for q in picks[b:b + 100]])[:, code].astype(float)
        harmed = (w * y).sum(axis=1)
        w = w[(harmed > 0) & (harmed < w.sum(axis=1))]
        if len(w):
            for m, v in scores.items():
                acc[m].append(weighted_ap(y, v, w))
    return {m: np.concatenate(v) for m, v in acc.items()}


def interval(d):
    return [float(d.mean()), *map(float, np.percentile(d, [2.5, 97.5]))]


def gate_passed():
    path = out("reproduce.json")
    assert os.path.exists(path), "run the reproduction check first"
    with open(path, encoding="utf-8") as f:
        res = json.load(f)
    assert set(res) == set(CASES) and all(v["passed"] for v in res.values()), "reproduction check not passed"


# ----- one-PLC-out models, kept per direction -----
def one_out(case, seed, ver, X, y):
    """Refitted main-test models. first/second = left-out PLC is the first/second of the scenario's group."""
    path = out("one_out", case, seed, f"{ver}.npz")
    if not os.path.exists(path):
        groups = X["plc_group"].astype(str).str.split("+")
        res = {}
        for name, feats in evaluate_feature_sets.feature_sets(X.columns).items():
            d = np.full((2, len(X)), np.nan)
            for plc, split in r.folds(X, plc_of(load_case(case)[1])).items():
                p = fit_predict(X, feats, [split], seed)
                for i in split[1]:
                    d[groups[i].index(plc), i] = p[i]
            res[f"{name}_first"], res[f"{name}_second"] = d
        save(path, y=y, **res)
    p = read(path)
    old = stored(case, seed, ver, y)
    two = n_plcs(X) == 2
    for name in r.MODELS:
        a, b = p[f"{name}_first"], p[f"{name}_second"]
        assert not np.isnan(a).any() and np.array_equal(~np.isnan(b), two)
        again = np.where(two, (a + np.where(two, b, 0)) / 2, a)
        gap = float(np.abs(again - old[name]).max())
        assert gap < 1e-6, ("stored predictions not reproduced", case, seed, ver, name, gap)
    return p


def reproduce():
    os.makedirs(OUT, exist_ok=True)
    res = {}
    for case in CASES:
        with open(os.path.join(s.OUT, f"{case}.json"), encoding="utf-8") as f:
            ref = json.load(f)
        res[case] = {"passed": False, "versions": {}}
        for ver in r.VERSIONS:
            t0 = time.time()
            X, y = data(case, ver)
            p = one_out(case, 0, ver, X, y)
            two = n_plcs(X) == 2
            avg = {m: np.where(two, (p[f"{m}_first"] + np.where(two, p[f"{m}_second"], 0)) / 2, p[f"{m}_first"])
                   .astype("float32") for m in r.MODELS}
            b = boot(text(X["scenario"]), y, avg, as_stored=True)
            row = {}
            for base in ("local", "graph"):
                new, old = interval(b["graph_dyn"] - b[base]), ref[f"0|{ver}"]["scenario"][f"over_{base}"]
                diff = max(abs(n - old[k]) for n, k in zip(new, ("mean", "lo", "hi")))
                assert diff < 0.0005, ("stored gain not reproduced", case, ver, base, new, old)
                row[base] = {"new": new, "stored": old, "largest_difference": diff}
            res[case]["versions"][ver] = row
            print(f"[{case}] {ver}: predictions and gains reproduced ({time.time() - t0:.0f} s)", flush=True)
        res[case]["passed"] = True
    dump(res, out("reproduce.json"))


# ----- check 1 -----
def pair_split(X, group):
    """Train on scenarios that touch neither PLC of the pair, predict the scenarios on that pair."""
    pair = set(group.split("+"))
    touched = X["plc_group"].astype(str).apply(lambda g: bool(pair & set(g.split("+")))).values
    return np.where(~touched)[0], np.where(X["plc_group"].astype(str).values == group)[0]


def pairs_of(X):
    return sorted({g for g in X["plc_group"].astype(str) if g.count("+") == 1})


def both(cases):
    gate_passed()
    for case in cases:
        for seed in BOTH_SEEDS[case]:
            for ver in r.VERSIONS:
                t0 = time.time()
                X, y = data(case, ver)
                one_out(case, seed, ver, X, y)
                t1 = time.time()
                path = out("both", case, seed, f"{ver}.npz")
                if not os.path.exists(path):
                    splits = [pair_split(X, g) for g in pairs_of(X)]
                    res = {m: fit_predict(X, f, splits, seed) for m, f in evaluate_feature_sets.feature_sets(X.columns).items()}
                    for v in res.values():
                        assert np.array_equal(~np.isnan(v), n_plcs(X) == 2)
                    save(path, y=y, **res)
                print(f"[{case}] seed {seed} {ver}: one out {t1 - t0:.0f} s, both out {time.time() - t1:.0f} s",
                      flush=True)


# ----- check 2 -----
def boosting():
    gate_passed()
    for case in CASES:
        owner = plc_of(load_case(case)[1])
        for ver in r.VERSIONS:
            path = out("boosting", case, f"{ver}.npz")
            if os.path.exists(path):
                continue
            t0 = time.time()
            X, y = data(case, ver)
            res = {}
            for name, feats in evaluate_feature_sets.feature_sets(X.columns).items():
                acc = []
                for tr, te in r.folds(X, owner).values():
                    p = np.full(len(X), np.nan)
                    if y[tr].min() == y[tr].max():
                        p[te] = y[tr][0]
                    else:
                        m = HistGradientBoostingClassifier(class_weight="balanced", early_stopping=False,
                                                           random_state=0)
                        p[te] = m.fit(X[feats].values[tr], y[tr]).predict_proba(X[feats].values[te])[:, 1]
                    acc.append(p)
                res[name] = np.nanmean(np.vstack(acc), axis=0)
            save(path, y=y, **res)
            print(f"[{case}] boosting {ver}: {time.time() - t0:.0f} s", flush=True)


# ----- check 3 -----
def builder(case):
    """The FeatureBuilder of the stored features, from the same saved attack-free run."""
    src = os.path.join(r.ROOT, "results", INPUTS[case])
    wn, plcs, areas, _ = load_case(case)
    flow, level, exp = (pd.read_pickle(os.path.join(src, f"{n}.pkl"))
                        for n in ("baseline_flow", "baseline_level", "expected_demand"))

    def level_at(tank, t_s):
        return float(level[tank].iloc[level.index.get_indexer([t_s], method="nearest")[0]])

    return FeatureBuilder(wn, parse_threshold_logic(wn), plc_of(plcs), areas, flow.mean(), flow.abs().max(),
                          level_at, exp.mean(), evaluate_feature_sets.HORIZON_H)


def group_state(fb, g, changed, start_h):
    """Spare capacity and storage time of one device group, as inside FeatureBuilder.scenario_features."""
    members = fb.groups.get(g, changed)
    need = sum(max(fb.mean_flow.get(m, 0), 0) for m in members)
    left = sum(fb.capacity[m] for m in members if m not in changed)
    red = min(10.0, left / need) if need > 1e-9 else 10.0
    lost = sum(max(fb.mean_flow.get(m, 0), 0) for m in changed)
    if g in fb.wn.tank_name_list and lost > 1e-9 and red < 1:
        tank = fb.wn.get_node(g)
        volume = fb.level_at(g, start_h * 3600) * np.pi * tank.diameter ** 2 / 4
        return red, min(volume / (lost * max(0.0, 1 - red)) / 3600, 1e3)
    return red, 1e3


def group_features(case, X):
    fb, shares, rows, many = builder(case), {}, [], 0
    first = X.drop_duplicates("scenario")
    for sc, acts, start_h in zip(first["scenario"], first["actuators"].astype(str), first["l_start_h"]):
        touched = defaultdict(list)
        for a in acts.split("+"):
            touched[fb.group_of.get(a, a)].append(a)
        many += len(touched) > 2
        state = {}
        for g, changed in touched.items():
            key = tuple(sorted(changed))
            if key not in shares:
                shares[key] = fb.area_share(fb.source_share(changed))
            state[g] = (shares[key], *group_state(fb, g, changed, start_h))
        low = min(v[1] for v in state.values()), min(v[2] for v in state.values())
        for area in fb.areas:
            top = sorted(state, key=lambda g: (-state[g][0][area], g))[:2]
            vals = [x for g in top for x in (state[g][0][area], state[g][1], state[g][2])]
            rows.append([sc, area, *vals, *MISSING * (2 - len(top)), *low])
    F = pd.DataFrame(rows, columns=["scenario", "area", *GROUP_COLS, "low_redundancy", "low_buffer_h"])
    Z = X[["scenario", "area"]].merge(F, on=["scenario", "area"], how="left", validate="one_to_one")
    assert Z[GROUP_COLS].notna().all().all()
    # the stored minimum values over groups must come out again
    assert np.allclose(Z["low_redundancy"], X["g_redundancy"], rtol=1e-6, atol=1e-9), "spare capacity differs"
    assert np.allclose(Z["low_buffer_h"], X["g_buffer_h"], rtol=1e-6, atol=1e-9), "storage time differs"
    one = X["scenario"].map(first.set_index("scenario")["actuators"].astype(str).apply(
        lambda t: len({fb.group_of.get(a, a) for a in t.split("+")}))).values == 1
    assert np.allclose(Z["p1_share"][one], X["g_share"][one], atol=1e-5), "source share differs"
    return X.assign(**{c: Z[c].values for c in GROUP_COLS}), many


def groups():
    gate_passed()
    info = {}
    for case in CASES:
        owner = plc_of(load_case(case)[1])
        X0, _ = data(case, "all")
        full, many = group_features(case, X0)
        info[case] = {"scenarios": int(X0["scenario"].nunique()), "more_than_two_groups": int(many)}
        dump(info, out("groups_info.json"))
        print(f"[{case}] stored values reproduced; scenarios with more than two groups: {many}", flush=True)
        for ver in r.VERSIONS:
            X, y = data(case, ver)
            X = X.merge(full[["scenario", "area", *GROUP_COLS]], on=["scenario", "area"], how="left",
                        validate="one_to_one")
            feats = evaluate_feature_sets.feature_sets(X.columns)["graph"] + ["g_share", *GROUP_COLS]
            splits = r.folds(X, owner)
            for seed in s.SEEDS:
                path = out("groups", case, seed, f"{ver}.npz")
                if os.path.exists(path):
                    continue
                t0 = time.time()
                acc = [fit_predict(X, feats, [f], seed) for f in splits.values()]
                save(path, y=y, new=np.nanmean(np.vstack(acc), axis=0))
                print(f"[{case}] groups seed {seed} {ver}: {time.time() - t0:.0f} s", flush=True)


# ----- check 4 -----
def runtime(n=20, name="runtime.json"):
    import platform
    import random

    import harm_definition_labels as lab
    from otc.logic import Segment

    os.makedirs(OUT, exist_ok=True)
    res = {"processor": platform.processor(), "logical_cores": os.cpu_count()}
    for case in CASES:
        X, y = data(case, "all")
        use = lab.solver_settings(case)
        ids = random.Random(0).sample(sorted(use), n)
        o = res[case] = {"scenarios": ids, "settings": {i: use[i] for i in ids}, "attack_free_s": {},
                         "attacked_s": [], "features_s": [], "prediction_s": []}
        for setting in sorted({use[i] for i in ids}):
            eng, scs = lab.build(case, setting)
            t0 = time.perf_counter()
            eng._simulate([Segment(0, lab.INF, eng.nominal)])
            o["attack_free_s"][setting] = time.perf_counter() - t0
            run = lab.Shares(eng)
            for i in ids:
                if use[i] == setting:
                    t0 = time.perf_counter()
                    run.run(scs[i])
                    o["attacked_s"].append(time.perf_counter() - t0)
            del eng, scs, run
        t0 = time.perf_counter()
        fb = builder(case)
        o["feature_setup_s"] = time.perf_counter() - t0
        feats = evaluate_feature_sets.feature_sets(X.columns)["graph_dyn"]
        t0 = time.perf_counter()
        model = evaluate_feature_sets.rf().fit(X[feats].values, y)
        o["training_s"] = time.perf_counter() - t0
        o["training_scenarios"] = int(X["scenario"].nunique())
        first = X.drop_duplicates("scenario").set_index("scenario")
        for i in ids:
            m = first.loc[i]
            t0 = time.perf_counter()
            rows = fb.scenario_features(str(m["actuators"]).split("+"), m["kind"], m["l_start_h"])
            t1 = time.perf_counter()
            model.predict_proba(pd.DataFrame(rows)[feats].values)
            o["features_s"].append(t1 - t0)
            o["prediction_s"].append(time.perf_counter() - t1)
        both_s = np.add(o["features_s"], o["prediction_s"])
        for k, v in (("attacked", o["attacked_s"]), ("features_and_prediction", both_s)):
            o[f"{k}_median_range_s"] = [float(np.median(v)), float(np.min(v)), float(np.max(v))]
        dump(res, out(name))
        print(f"[{case}] attack-free {o['attack_free_s']}, attacked {o['attacked_median_range_s']}, "
              f"features + prediction {o['features_and_prediction_median_range_s']}, "
              f"training {o['training_s']:.1f}", flush=True)


def trial():
    gate_passed()
    for case in ("net6", "richmond"):
        X, _ = data(case, "all")
        pairs = pairs_of(X)
        t0 = time.time()
        for feats in evaluate_feature_sets.feature_sets(X.columns).values():
            fit_predict(X, feats, [pair_split(X, pairs[0])], 0)
        secs = time.time() - t0
        runs = 2 * len(BOTH_SEEDS[case])
        print(f"[{case}] one pair, three models: {secs:.1f} s; {len(pairs)} pairs x {runs} runs: "
              f"{secs * len(pairs) * runs / 3600:.2f} h", flush=True)
    runtime(3, "runtime_trial.json")


# ----- summary -----
def verdict(rows):
    """rows: one [mean, lo, hi] per seed."""
    n = len(rows)
    above, positive = sum(x[1] > 0 for x in rows), all(x[0] > 0 for x in rows)
    level = 2 if above == n else 1 if positive and above >= (n + 1) // 2 else 0
    return {"mean": float(np.mean([x[0] for x in rows])), "above_zero": above, "seeds": n, "level": level,
            "per_seed": rows}


def weaker(by_version):
    return RANK[min(v["level"] for v in by_version.values())]


def sum_both(case):
    res = {"judged": {}, "one_out_like_for_like": {}, "difference": {}, "plc_group": {}, "all_scenarios": {},
           "ap": {}, "verdict": {}}
    for ver in r.VERSIONS:
        X, y = data(case, ver)
        m = n_plcs(X) == 2
        units, plc = text(X["scenario"]), text(X["plc_group"])
        acc = defaultdict(lambda: defaultdict(list))
        aps = defaultdict(list)
        for seed in BOTH_SEEDS[case]:
            new, old = read(out("both", case, seed, f"{ver}.npz")), one_out(case, seed, ver, X, y)
            assert (new.pop("y") == y).all()
            st = stored(case, seed, ver, y)
            sc = {k: v[m] for k, v in new.items()}
            sc.update({k: v[m] for k, v in old.items() if k != "y"})
            b = boot(units[m], y[m], sc)
            for k in r.MODELS:
                b[f"{k}_like"] = (b[f"{k}_first"] + b[f"{k}_second"]) / 2
                aps[k].append(float(ap(y[m], sc[k])))
                aps[f"{k}_like"].append(float(ap(y[m], sc[f"{k}_first"]) + ap(y[m], sc[f"{k}_second"])) / 2)
            pb = boot(plc[m], y[m], {k: sc[k] for k in r.MODELS})
            ab = boot(units, y, {k: np.where(m, new[k], st[k]) for k in r.MODELS})
            for g, (hi, lo) in GAINS.items():
                like = b[f"{hi}_like"] - b[f"{lo}_like"]
                acc["judged"][g].append(interval(b[hi] - b[lo]))
                acc["one_out_like_for_like"][g].append(interval(like))
                acc["difference"][g].append(interval(b[hi] - b[lo] - like))
                acc["plc_group"][g].append(interval(pb[hi] - pb[lo]))
                acc["all_scenarios"][g].append(interval(ab[hi] - ab[lo]))
        res["ap"][ver] = {k: float(np.mean(v)) for k, v in aps.items()}
        for part, gains in acc.items():
            for g, rows in gains.items():
                v = verdict(rows)
                if part == "difference":
                    v = {"mean": v["mean"], "below_zero": sum(x[2] < 0 for x in rows), "seeds": len(rows),
                         "per_seed": rows}
                res[part].setdefault(g, {})[ver] = v
    res["verdict"] = {g: weaker(v) for g, v in res["judged"].items()}
    return res


def sum_boosting(case):
    res = {"gains": {}, "ap": {}, "against_forest": {}, "subsets": {}, "plc_group": {}}
    for ver in r.VERSIONS:
        X, y = data(case, ver)
        units, n = text(X["scenario"]), n_plcs(X)
        p = read(out("boosting", case, f"{ver}.npz"))
        assert (p.pop("y") == y).all()
        b = boot(units, y, p, as_stored=True)
        pb = boot(text(X["plc_group"]), y, p, as_stored=True)
        forest = [boot(units, y, {k: stored(case, i, ver, y)[k] for k in r.MODELS}, as_stored=True)
                  for i in s.SEEDS]
        res["ap"][ver] = {"boosting": {k: float(ap(y, v)) for k, v in p.items()}, "forest": {
            k: float(np.mean([ap(y, stored(case, i, ver, y)[k]) for i in s.SEEDS])) for k in r.MODELS}}
        for g, (hi, lo) in GAINS.items():
            res["gains"].setdefault(g, {})[ver] = interval(b[hi] - b[lo])
            res["plc_group"].setdefault(g, {})[ver] = interval(pb[hi] - pb[lo])
            d = [interval((b[hi] - b[lo]) - (f[hi] - f[lo])) for f in forest]
            res["against_forest"].setdefault(g, {})[ver] = {
                "below_zero": sum(x[2] < 0 for x in d), "above_zero": sum(x[1] > 0 for x in d), "per_seed": d}
        for k in (1, 2):
            m = n == k
            sb = boot(units[m], y[m], {a: v[m] for a, v in p.items()})
            res["subsets"].setdefault(str(k), {})[ver] = {g: interval(sb[hi] - sb[lo])
                                                          for g, (hi, lo) in GAINS.items()}
    res["verdict"] = {g: "Holds" if all(x[1] > 0 for x in v.values()) else "Does not hold"
                      for g, v in res["gains"].items()}
    return res


def sum_groups(case):
    pairs = {"over_local": "local", "over_graph": "graph", "over_without_score": "without_score"}
    parts = {"gains": None, "plc_group": None, "one_plc": 1, "two_plcs": 2}
    res = {k: {} for k in parts}
    res["ap"] = {}
    for ver in r.VERSIONS:
        X, y = data(case, ver)
        n = n_plcs(X)
        acc = defaultdict(lambda: defaultdict(list))
        aps = []
        for seed in s.SEEDS:
            st = stored(case, seed, ver, y)
            p = {k: st[k] for k in ("local", "graph")}
            old, new = (read(f) for f in (os.path.join(WITHOUT_SCORE_OUT, f"preds_{case}_{seed}_{ver}.npz"),
                                          out("groups", case, seed, f"{ver}.npz")))
            assert (old["y"] == y).all() and (new["y"] == y).all()
            p["without_score"], p["new"] = old["new"], new["new"]
            aps.append(float(ap(y, p["new"])))
            for part, k in parts.items():
                m = np.ones(len(y), bool) if k is None else n == k
                unit = text(X["plc_group" if part == "plc_group" else "scenario"])
                b = boot(unit[m], y[m], {a: v[m] for a, v in p.items()}, as_stored=k is None)
                for g, base in pairs.items():
                    acc[part][g].append(interval(b["new"] - b[base]))
        res["ap"][ver] = float(np.mean(aps))
        for part, gains in acc.items():
            for g, rows in gains.items():
                res[part].setdefault(g, {})[ver] = verdict(rows)
    res["verdict"] = {g: weaker(v) for g, v in res["gains"].items()}
    return res


def top_share(score, harmed, k):
    """Expected share of the harmed areas among the top k, with ties in random order."""
    got = 0.0
    for v in np.unique(score[harmed]):
        tied = score == v
        slots = np.clip(k - (score > v).sum(), 0, tied.sum())
        got += (tied & harmed).sum() * slots / tied.sum()
    return got / harmed.sum()


def sum_top(case):
    X, y = data(case, "all")
    rows = [np.where(X["scenario"].values == i)[0] for i in X["scenario"][y == 1].unique()]
    res = {"harmful_scenarios": len(rows), "mean_harmed_areas": float(np.mean([y[i].sum() for i in rows])),
           "best_possible": [float(np.mean([min(k, y[i].sum()) / y[i].sum() for i in rows])) for k in (1, 2, 3)]}
    for m in r.MODELS:
        per = []
        for seed in s.SEEDS:
            v = stored(case, seed, "all", y)[m]
            per.append([np.mean([top_share(v[i], y[i] == 1, k) for i in rows]) for k in (1, 2, 3)])
        res[m] = {"mean": np.mean(per, axis=0).tolist(), "min": np.min(per, axis=0).tolist(),
                  "max": np.max(per, axis=0).tolist()}
    return res


def summary():
    gate_passed()
    res = {"both_unseen": {c: sum_both(c) for c in BOTH_SEEDS}}
    dump(res, out("summary.json"))
    for key, f in (("boosting", sum_boosting), ("groups", sum_groups), ("top_ranks", sum_top)):
        res[key] = {c: f(c) for c in CASES}
        dump(res, out("summary.json"))
        print(f"{key} done", flush=True)
    for part in ("both_unseen", "boosting", "groups"):
        for c, o in res[part].items():
            print(part, c, o["verdict"], flush=True)


if __name__ == "__main__":
    s.use_new_ctown()
    os.makedirs(OUT, exist_ok=True)
    step = sys.argv[1]
    if step == "both":
        both(sys.argv[2].split(","))
    else:
        {"reproduce": reproduce, "trial": trial, "boosting": boosting, "groups": groups, "runtime": runtime,
         "summary": summary}[step]()
