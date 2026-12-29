"""Further checks per PLC, per dynamic input, on the reduced C-Town versions and on area groupings.

  python analysis/controller_input_checks.py per_plc              check 1
  python analysis/controller_input_checks.py inputs ctown,richmond  check 2 (or net6)
  python analysis/controller_input_checks.py warnings             check 3, re-simulates the reduced C-Town versions
  python analysis/controller_input_checks.py loops                check 4
  python analysis/controller_input_checks.py timestep             check 5, stored rows only
  python analysis/controller_input_checks.py group_labels         check 6, re-simulates Richmond once per scenario
  python analysis/controller_input_checks.py groupings            check 6, features, models and gains
  add --trial to stop after a small part

Everything is saved per seed in results/controller_input_checks, so a stopped run resumes.
"""
import json
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "2")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import average_precision_score as ap  # noqa: E402

import further_checks as c9  # noqa: E402
from further_checks import boot, data, dump, fit_predict, interval, plc_of, r, read, s, save, stored, text, verdict  # noqa: E402
import evaluate_feature_sets  # noqa: E402
import harm_definition_labels as hl  # noqa: E402
from otc.cases import kmeans_areas, load_case  # noqa: E402
from otc.coupling import remove_pipes  # noqa: E402
from otc.features import FeatureBuilder  # noqa: E402
from otc.logic import parse_threshold_logic  # noqa: E402

OUT = os.path.join(r.ROOT, "results", "controller_input_checks")
COUPLING_DIR = os.path.join(r.ROOT, "results", "coupling")
REDUCED = ("c033", "c067", "c100")
DYN = {"share": "g_share", "redundancy": "g_redundancy", "buffer": "g_buffer_h", "score": "g_m4a"}
GAINS = c9.GAINS
GROUPINGS = {"k6_s0": (6, 0), "k10_s0": (10, 0), "k8_s1": (8, 1), "k8_s2": (8, 2)}
TRIAL = "--trial" in sys.argv


def out(*parts):
    return os.path.join(OUT, "_".join(str(p) for p in parts))


def seeds(n=10):
    return range(1 if TRIAL else n)


def input_sets(cols, minus_score=True):
    f = evaluate_feature_sets.feature_sets(cols)
    sets = {f"plus_{k}": f["graph"] + [c] for k, c in DYN.items()}
    sets.update({f"minus_{k}": [x for x in f["graph_dyn"] if x != c] for k, c in DYN.items()
                 if minus_score or k != "score"})
    return sets


def input_preds(case, seed, ver, X, y, owner):
    """Predictions with one dynamic input added or removed, next to the stored main models."""
    sets = input_sets(X.columns, minus_score=False)
    p = fit_sets(out("inputs", case, seed, f"{ver}.npz"), X, y, owner, sets, seed)
    st = stored(case, seed, ver, y)
    old = read(os.path.join(c9.WITHOUT_SCORE_OUT, f"preds_{case}_{seed}_{ver}.npz"))
    assert (old["y"] == y).all()
    return {**{k: p[k] for k in sets}, "minus_score": old["new"], **{k: st[k] for k in r.MODELS}}


def fit_sets(path, X, y, owner, sets, seed):
    """Leave-one-PLC-out predictions of several feature sets, averaged over the PLCs a scenario touches."""
    if os.path.exists(path):
        p = read(path)
        assert (p["y"] == y).all() and set(sets) <= set(p)
        return p
    splits = r.folds(X, owner)
    res = {}
    for name, feats in sets.items():
        res[name] = np.nanmean(np.vstack([fit_predict(X, feats, [f], seed) for f in splits.values()]), axis=0)
    save(path, y=y, **res)
    return read(path)


def gains_of(X, y, p, pairs, mask=None):
    m = np.ones(len(y), bool) if mask is None else mask
    b = boot(text(X["scenario"])[m], y[m], {k: v[m] for k, v in p.items() if k != "y"}, as_stored=True)
    return {g: interval(b[a] - b[z]) for g, (a, z) in pairs.items()}


def collect(rows):
    """list over seeds of {gain: interval} -> {gain: verdict}, plus how often the interval is below zero."""
    return {g: {**verdict([x[g] for x in rows]), "below_zero": sum(x[g][2] < 0 for x in rows)} for g in rows[0]}


# ----- check 1 -----
def per_plc():
    res = {}
    for case in ("ctown", "richmond"):
        owner = plc_of(load_case(case)[1])
        res[case] = {}
        for ver in r.VERSIONS:
            X, y = data(case, ver)
            groups = X["plc_group"].astype(str).str.split("+")
            acc = {}
            for seed in seeds():
                keep = c9.OUT
                if case == "ctown" and seed > 0:
                    c9.OUT = OUT                   # new files go to this check's own folder
                try:
                    p = c9.one_out(case, seed, ver, X, y)
                finally:
                    c9.OUT = keep
                for plc, (_, te) in r.folds(X, owner).items():
                    first = np.array([groups[i][0] == plc for i in te])
                    q = {m: np.where(first, p[f"{m}_first"][te], p[f"{m}_second"][te]) for m in r.MODELS}
                    assert not any(np.isnan(v).any() for v in q.values())
                    sub = X.iloc[te]
                    a = acc.setdefault(plc, {"scenarios": int(sub["scenario"].nunique()), "pairs": len(te),
                                             "harmed": int(y[te].sum()), "ap": [], "rows": []})
                    a["ap"].append([float(ap(y[te], q[m])) for m in r.MODELS])
                    a["rows"].append(gains_of(sub, y[te], q, GAINS))
            res[case][ver] = {k: {**{x: v[x] for x in ("scenarios", "pairs", "harmed")},
                                  "ap": dict(zip(r.MODELS, np.mean(v["ap"], axis=0).tolist())),
                                  "gains": collect(v["rows"])} for k, v in acc.items()}
            print(f"[per PLC] {case} {ver} done", flush=True)
    if not TRIAL:
        dump(res, out("per_plc.json"))


# ----- check 2 -----
def inputs(cases):
    for case in cases:
        owner = plc_of(load_case(case)[1])
        res = {}
        for ver in r.VERSIONS:
            X, y = data(case, ver)
            acc, aps = [], []
            for seed in seeds(5 if case == "net6" else 10):
                t0 = time.time()
                q = input_preds(case, seed, ver, X, y, owner)
                pairs = {k: (k, "graph") if k.startswith("plus") else ("graph_dyn", k) for k in q
                         if k not in r.MODELS}
                acc.append(gains_of(X, y, q, pairs))
                aps.append({k: float(ap(y, v)) for k, v in q.items()})
                print(f"[inputs] {case} {ver} seed {seed}: {time.time() - t0:.0f} s", flush=True)
            res[ver] = {"ap": pd.DataFrame(aps).mean().to_dict(), "gains": collect(acc)}
        if not TRIAL:
            dump(res, out(f"inputs_{case}.json"))


# ----- check 3 -----
def reduced_network(tag):
    with open(os.path.join(COUPLING_DIR, tag, "network.json"), encoding="utf-8") as f:
        nj = json.load(f)
    wn, plcs, areas, cfg = load_case("ctown")
    return remove_pipes(wn, nj["removed_pipes"]), plcs, areas, cfg


def warnings_():
    summary = {}
    for tag in REDUCED:
        path = out(f"warnings_{tag}.csv")
        lab = pd.read_csv(os.path.join(COUPLING_DIR, tag, "labels.csv"))
        wn, plcs, areas, cfg = reduced_network(tag)
        eng = hl.ConsequenceEngine(wn, plcs, horizon_h=hl.HORIZON_H, areas=areas)
        base_flag = bool(eng.last_unbalanced)
        acts = [a for p in plcs for a in p.get("actuators", [])]
        scs = {x.id: x for x in hl.generate(acts, eng.plc_of, eng.nominal, pair_sample=cfg["pair_sample"],
                                            plc_pair_sample=cfg["plc_pair_sample"])}
        ids = list(dict.fromkeys(lab["scenario"]))
        assert set(ids) == set(scs)
        done = set(pd.read_csv(path)["scenario"]) if os.path.exists(path) else set()
        sh = hl.Shares(eng)
        t0 = time.time()
        for n, sid in enumerate(ids[:4] if TRIAL else ids):
            if sid in done:
                continue
            _, table = sh.run(scs[sid])
            pd.DataFrame([{"scenario": sid, "area": a, "share90": v["share90"],
                           "unbalanced": int(eng.last_unbalanced)} for a, v in table.items()]
                         ).to_csv(path, mode="a", header=not os.path.exists(path), index=False)
            if n % 50 == 0:
                print(f"[warnings] {tag} {n + 1}/{len(ids)}: {time.time() - t0:.0f} s", flush=True)
        new = pd.read_csv(path)
        m = new.merge(lab[["scenario", "area", "affected"]], on=["scenario", "area"], validate="one_to_one")
        assert len(m) == len(new)
        differ = int(((m["share90"] >= 0.05).astype(int) != m["affected"]).sum())
        summary[tag] = {"attack_free_warning": base_flag, "scenarios": int(new["scenario"].nunique()),
                        "with_warning": int(new.groupby("scenario")["unbalanced"].max().sum()),
                        "labels_differing": differ}
        print(f"[warnings] {tag}: {summary[tag]}", flush=True)
        del eng, sh, scs
    if not TRIAL:
        dump(summary, out("warnings.json"))


# ----- check 4 -----
def loops():
    owner = plc_of(load_case("ctown")[1])
    res = {}
    for tag in ("full", *REDUCED):
        if tag == "full":
            X, y = data("ctown", "all")
        else:
            X = pd.read_csv(os.path.join(COUPLING_DIR, tag, "features_with_preds.csv"))
            X = X[[c for c in X.columns if not c.startswith("p_")]]
            y = X["affected"].values
        between = X["g_share"].between(0.05, 0.95)
        desc = {"harmed": int(y.sum()),
                "corr_share_reach": float(np.corrcoef(X["g_share"], X["f_reach"])[0, 1]),
                "share_between": float(between.mean()), "reach_between": float(X["f_reach"].between(0.05, 0.95).mean()),
                "ap_share": float(ap(y, X["g_share"])), "ap_reach": float(ap(y, X["f_reach"])),
                "redundancy_quartiles": X["g_redundancy"].quantile([0, .25, .5, .75, 1]).round(3).tolist(),
                "harmed_with_spare": float((X["g_redundancy"][y == 1] >= 1).mean()),
                "not_harmed_no_spare": float((X["g_redundancy"][y == 0] < 1).mean())}
        sets = {**evaluate_feature_sets.feature_sets(X.columns), **input_sets(X.columns)}
        warn = out(f"warnings_{tag}.csv")
        ok = None
        if tag != "full" and os.path.exists(warn):
            w = pd.read_csv(warn).groupby("scenario")["unbalanced"].max()
            ok = X["scenario"].map(w).values == 0
        acc, clean, aps = [], [], []
        for seed in seeds():
            t0 = time.time()
            p = input_preds("ctown", seed, "all", X, y, owner) if tag == "full" else \
                fit_sets(out("loops", tag, seed, "all.npz"), X, y, owner, sets, seed)
            pairs = {**GAINS, **{k: (k, "graph") for k in sets if k.startswith("plus")},
                     **{k: ("graph_dyn", k) for k in sets if k.startswith("minus")}}
            acc.append(gains_of(X, y, p, pairs))
            if ok is not None and not ok.all():
                clean.append(gains_of(X, y, p, GAINS, ok))
            aps.append({k: float(ap(y, p[k])) for k in sets})
            print(f"[loops] {tag} seed {seed}: {time.time() - t0:.0f} s", flush=True)
        res[tag] = {"descriptors": desc, "ap": pd.DataFrame(aps).mean().to_dict(), "gains": collect(acc),
                    "tested_without_warned": collect(clean) if clean else None}
    if not TRIAL:
        dump(res, out("loops.json"))


# ----- check 5 -----
def timestep():
    import label_timestep as tstep
    key = ["scenario", "area"]
    old = pd.read_csv(tstep.FINER_ROWS)
    one = pd.concat([old[old["step"] == "finer_1min"], pd.read_csv(tstep.ROWS)])[key + ["share90", "unbalanced"]]
    five = old[old["step"] == "fine_5min"][key + ["share90", "unbalanced"]]
    ref = r.load("richmond")[key + ["share90", "unbalanced"]]
    res = {}
    for name, a, b in (("15min_5min", ref, five), ("15min_1min", ref, one), ("5min_1min", five, one)):
        m = a.merge(b, on=key, suffixes=("_a", "_b"), validate="one_to_one")
        m = m[(m["unbalanced_a"] == 0) & (m["unbalanced_b"] == 0)]
        ha, hb = m["share90_a"] >= 0.05, m["share90_b"] >= 0.05
        d = ha != hb
        low = m[["share90_a", "share90_b"]].min(axis=1)
        high = m[["share90_a", "share90_b"]].max(axis=1)
        res[name] = {"pairs": len(m), "changed": int(d.sum()), "harm_gained": int((~ha & hb).sum()),
                     "harm_lost": int((ha & ~hb).sum()), "scenarios_changed": int(m[d]["scenario"].nunique()),
                     "areas_changed": m[d]["area"].value_counts().to_dict(),
                     "changed_with_zero_on_one_side": int((low[d] == 0).sum()),
                     "changed_larger_share_quartiles": high[d].quantile([.25, .5, .75]).round(3).tolist(),
                     "unchanged_harmed_share_quartiles":
                         high[~d & ha].quantile([.25, .5, .75]).round(3).tolist()}
    dump(res, out("timestep.json"))
    print(json.dumps(res, indent=1), flush=True)


# ----- check 6 -----
def group_labels():
    eng, scs = hl.build("richmond", "strict_15min")
    sh = hl.Shares(eng)
    base = eng.areas
    areas = {"k8_s0": base, **{n: kmeans_areas(eng.base_wn, *v) for n, v in GROUPINGS.items()}}
    for n, a in areas.items():
        assert sorted(j for v in a.values() for j in v) == sorted(sh.js), n
    dump({n: {a: v for a, v in x.items()} for n, x in areas.items()}, out("grouping_areas.json"))
    path = out("grouping_labels.csv")
    done = set(pd.read_csv(path)["scenario"]) if os.path.exists(path) else set()
    ids = list(hl.solver_settings("richmond"))
    t0 = time.time()
    for n, sid in enumerate(ids[:4] if TRIAL else ids):
        if sid in done:
            continue
        eng.areas = base
        run, _ = sh.run(scs[sid])
        flag, rows = int(eng.last_unbalanced), []
        for g, a in areas.items():
            eng.areas = a
            rows += [{"scenario": sid, "grouping": g, "area": k, "share90": v["share90"], "unbalanced": flag}
                     for k, v in sh.table(run, scs[sid].start_s).items()]
        pd.DataFrame(rows).to_csv(path, mode="a", header=not os.path.exists(path), index=False)
        if n % 20 == 0:
            print(f"[grouping labels] {n + 1}/{len(ids)}: {time.time() - t0:.0f} s", flush=True)
    new = pd.read_csv(path)
    m = new[new["grouping"] == "k8_s0"].merge(hl.stored_labels("richmond")[["scenario", "area", "affected"]],
                                              on=["scenario", "area"], validate="one_to_one")
    bad = int(((m["share90"] >= 0.05).astype(int) != m["affected"]).sum())
    print(f"[grouping labels] {new['scenario'].nunique()} scenarios, stored labels differing: {bad}", flush=True)
    assert bad == 0


def grouping_table(name, areas, labels):
    """Features and labels for one grouping, built as in the main tables."""
    fb0 = c9.builder("richmond")
    wn, plcs, _, _ = load_case("richmond")
    fb = FeatureBuilder(wn, parse_threshold_logic(wn), plc_of(plcs), areas, fb0.mean_flow, fb0.max_flow,
                        fb0.level_at, fb0.exp_mean, evaluate_feature_sets.HORIZON_H)
    with open(os.path.join(r.ROOT, "results", "richmond_labels", "scenarios.json"), encoding="utf-8") as f:
        meta = json.load(f)
    rows = [{"scenario": m["id"], "plc_group": m["plc_group"], "actuators": "+".join(m["actuators"]), **x}
            for m in meta for x in fb.scenario_features(m["actuators"], m["kind"], m["start_h"])]
    lab = labels[labels["grouping"] == name][["scenario", "area", "share90", "unbalanced"]]
    X = pd.DataFrame(rows).merge(lab, on=["scenario", "area"], validate="one_to_one")
    assert len(X) == len(rows)
    X["affected"] = (X["share90"] >= 0.05).astype(int)
    return X


def groupings():
    owner = plc_of(load_case("richmond")[1])
    labels = pd.read_csv(out("grouping_labels.csv"))
    with open(out("grouping_areas.json"), encoding="utf-8") as f:
        areas = json.load(f)
    old, _ = data("richmond", "all")
    X = grouping_table("k8_s0", areas["k8_s0"], labels)
    m = old.merge(X, on=["scenario", "area"], suffixes=("", "_new"), validate="one_to_one")
    assert len(m) == len(old) and (m["affected"] == m["affected_new"]).all()
    for c in evaluate_feature_sets.feature_sets(old.columns)["graph_dyn"]:
        assert np.allclose(m[c].astype(float), m[c + "_new"].astype(float), rtol=1e-6, atol=1e-6), ("feature differs", c)
    print("[groupings] original grouping reproduced", flush=True)
    res = {}
    for name in GROUPINGS:
        X0 = grouping_table(name, areas[name], labels)
        res[name] = {"junctions": {k: len(v) for k, v in areas[name].items()}}
        for ver in r.VERSIONS:
            X = X0 if ver == "all" else X0[X0["unbalanced"] == 0].reset_index(drop=True)
            y = X["affected"].values
            acc, aps = [], []
            for seed in seeds():
                p = fit_sets(out("groupings", name, seed, f"{ver}.npz"), X, y, owner,
                             evaluate_feature_sets.feature_sets(X.columns), seed)
                acc.append(gains_of(X, y, p, GAINS))
                aps.append([float(ap(y, p[k])) for k in r.MODELS])
            res[name][ver] = {"pairs": len(y), "harmed": int(y.sum()),
                              "ap": dict(zip(r.MODELS, np.mean(aps, axis=0).tolist())), "gains": collect(acc)}
            print(f"[groupings] {name} {ver} done", flush=True)
    if not TRIAL:
        dump(res, out("groupings.json"))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    s.use_new_ctown()                              # C-Town with the re-solved scenarios, as in the main results
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    t = time.time()
    if args[0] == "inputs":
        inputs(args[1].split(","))
    else:
        {"per_plc": per_plc, "warnings": warnings_, "loops": loops, "timestep": timestep,
         "group_labels": group_labels, "groupings": groupings}[args[0]]()
    print(f"[done] {args[0]}: {time.time() - t:.0f} s", flush=True)
