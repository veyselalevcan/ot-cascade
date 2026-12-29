"""Richmond analyses repeated with contradictory junction-steps ignored.

The existing analysis scripts are reused unchanged. Only their label source, output folder and stored
predictions are redirected, so nothing under results/ outside results/pressure_rule_analyses is written.
Usage: python analysis/pressure_rule_analyses.py <stage> [<stage> ...] [--gate] [--trial]
  --gate   original labels, seed 0 only, compared with the stored values
  --trial  first scenarios (label stages) or seed 0 only (training stages), written to a trial folder
"""
import json
import os
import shutil
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score as ap
from sklearn.model_selection import GroupKFold

ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]                        # the reused modules read sys.argv
GATE, TRIAL = "--gate" in ARGS, "--trial" in ARGS
STAGES = [a for a in ARGS if not a.startswith("--")]

import harm_definition_eval as r  # noqa: E402
import ten_seeds as s  # noqa: E402
import without_score as ws  # noqa: E402
import further_checks as c9  # noqa: E402
import controller_input_checks as inputs_mod  # noqa: E402
import pressure_rule as press  # noqa: E402  (also adds the third gain to tstep)
import label_timestep as tstep  # noqa: E402
import richmond_finer_steps as fs  # noqa: E402
import harm_definition_labels as hl  # noqa: E402
import evaluate_feature_sets  # noqa: E402
from otc.cases import kmeans_areas, load_case  # noqa: E402
from otc.plant import plc_of  # noqa: E402

OUT_ROOT = os.path.join(r.ROOT, "results", "pressure_rule_analyses")
MAIN = os.path.join(OUT_ROOT, "gate" if GATE else "trial" if TRIAL else "main")
NOSCORE = os.path.join(MAIN, "noscore")
KEY = ["scenario", "area"]
SHARES = ["share80", "share90", "share95"]
SEEDS = [0] if GATE or TRIAL else list(range(10))
ORIGINAL = {"one_min_rows": tstep.ROWS, "step_rows": tstep.FINER_ROWS, "inputs_mod": inputs_mod.OUT, "further": c9.OUT}


def path(name):
    return os.path.join(MAIN, name)


def load_json(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def setup():
    os.makedirs(NOSCORE, exist_ok=True)
    s.SEEDS = SEEDS
    inputs_mod.seeds = lambda n=10: SEEDS
    c9.OUT = inputs_mod.OUT = tstep.OUT = MAIN
    c9.CASES, c9.BOTH_SEEDS, c9.gate_passed = ("richmond",), {"richmond": SEEDS}, lambda: None
    if GATE:
        return
    raw, (_, J) = r.load, press.joined()         # joined() reads the original data, so it comes before the redirect
    new = raw("richmond")
    for c in SHARES:
        new[c] = J["new_" + c].values
    assert int((new["share90"] >= 0.05).sum()) == 278
    r.load = lambda case: new.copy() if case == "richmond" else raw(case)
    X, y = ws.data("richmond", "all")
    assert int(y.sum()) == 278 and (X["affected"].values == y).all(), "new labels not in use"
    convert()
    s.OUT, ws.OUT, c9.WITHOUT_SCORE_OUT = MAIN, NOSCORE, NOSCORE


def convert():
    """Main predictions for the new labels, already trained, in the layout the other scripts expect."""
    for ver in r.VERSIONS:
        X, y = ws.data("richmond", ver)
        for seed in SEEDS:
            p = c9.read(os.path.join(press.OUT, f"preds_consistent_{ver}_{seed}.npz"))
            assert (p["y"] == y).all(), (ver, seed)
            name = f"preds_richmond_{seed}_{ver}.npz"
            if not os.path.exists(path(name)):
                c9.save(path(name), y=y, rule=X["g_m4a"].values, **{m: p[m] for m in r.MODELS})
                c9.save(os.path.join(NOSCORE, name), y=y, new=p["new"])


# ----- labels that need new hydraulic runs -----
def group_labels():
    eng, scs = hl.build("richmond", "strict_15min")
    old, new = hl.Shares(eng), press.Consistent(eng)
    base = eng.areas
    areas = {"k8_s0": base, **{n: kmeans_areas(eng.base_wn, *v) for n, v in inputs_mod.GROUPINGS.items()}}
    areas = {n: {a: list(v) for a, v in x.items()} for n, x in areas.items()}
    assert areas == load_json(os.path.join(ORIGINAL["inputs_mod"], "grouping_areas.json")), "groupings differ"
    c9.dump(areas, path("grouping_areas.json"))
    f = path("grouping_labels.csv")
    done = set(pd.read_csv(f)["scenario"]) if os.path.exists(f) else set()
    ids, t0 = list(hl.solver_settings("richmond")), time.time()
    for n, sid in enumerate(ids[:3] if TRIAL else ids, 1):
        if sid in done:
            continue
        eng.areas = base
        run, _ = old.run(scs[sid])
        flag, rows = int(eng.last_unbalanced), []
        for g, a in areas.items():
            eng.areas = a
            u, v = (x.table(run, scs[sid].start_s) for x in (old, new))
            rows += [{"scenario": sid, "grouping": g, "area": k, "share90": v[k]["share90"], "unbalanced": flag,
                      "old_share90": u[k]["share90"]} for k in u]
        pd.DataFrame(rows).to_csv(f, mode="a", header=not os.path.exists(f), index=False)
        if n % 20 == 0:
            print(f"[grouping labels] {n}/{len(ids)}: {time.time() - t0:.0f} s", flush=True)
    L = pd.read_csv(f)
    a = L.merge(pd.read_csv(os.path.join(ORIGINAL["inputs_mod"], "grouping_labels.csv")), validate="one_to_one",
                on=["scenario", "grouping", "area"], suffixes=("", "_ref"))
    b = L[L["grouping"] == "k8_s0"].merge(pd.read_csv(press.ROWS), on=KEY, validate="one_to_one", suffixes=("", "_ref"))
    assert len(a) == len(L) and (a["unbalanced"] == a["unbalanced_ref"]).all()
    gaps = [float((x[c] - x["share90_ref"]).abs().max()) for x, c in ((a, "old_share90"), (b, "share90"))]
    assert max(gaps) < 1e-9, gaps
    print(f"[grouping labels] {L['scenario'].nunique()} scenarios, stored original and new shares reproduced", flush=True)


def step_labels():
    ref = pd.concat([pd.read_csv(ORIGINAL["step_rows"]), pd.read_csv(ORIGINAL["one_min_rows"]).assign(step="finer_1min")])
    f = path("step_labels.csv")
    for step in ("fine_5min", "finer_1min"):
        have = pd.read_csv(f) if os.path.exists(f) else pd.DataFrame(columns=["step", "scenario"])
        done = set(have[have["step"] == step]["scenario"])
        ids = sorted(ref[ref["step"] == step]["scenario"].unique())
        todo = [i for i in (ids[:2] if TRIAL else ids) if i not in done]
        if not todo:
            continue
        t0 = time.time()
        eng, scs, base_flag = fs.build(step)
        assert not base_flag
        old, new = hl.Shares(eng), press.Consistent(eng)
        for n, sid in enumerate(todo, 1):
            tstep.disk_check()
            run, a = old.run(scs[sid])
            flag, b = int(eng.last_unbalanced), new.table(run, scs[sid].start_s)
            pd.DataFrame([{"step": step, "scenario": sid, "area": k, **{"old_" + c: a[k][c] for c in SHARES},
                           **{c: b[k][c] for c in SHARES}, "tth": b[k]["tth_ref_min"], "flag": flag}
                          for k in sorted(a)]).to_csv(f, mode="a", header=not os.path.exists(f), index=False)
            if n % 20 == 0:
                print(f"[step labels] {step} {n}/{len(todo)}: {time.time() - t0:.0f} s", flush=True)
        del eng, old, new, scs
    L = pd.read_csv(f)
    m = L.merge(ref, on=["step", *KEY], suffixes=("", "_ref"), validate="one_to_one")
    gap = max(float((m["old_" + c] - m[c + "_ref"]).abs().max()) for c in SHARES)
    assert len(m) == len(L) and gap < 1e-9 and (m["flag"] == m["unbalanced"]).all(), ("stored rows differ", gap)
    print(f"[step labels] {len(L)} rows, stored original shares reproduced", flush=True)
    if TRIAL:
        return
    assert len(L) == len(ref)
    new = L[["step", *KEY, *SHARES]]
    for src, dst, step in ((ORIGINAL["step_rows"], "rows.csv", None), (ORIGINAL["one_min_rows"], "rows_1min.csv", "finer_1min")):
        o = pd.read_csv(src)
        x = (o if step is None else o.assign(step=step)).drop(columns=SHARES)
        x = x.merge(new, on=["step", *KEY], how="left", validate="one_to_one")
        assert len(x) == len(o) and x["share90"].notna().all()
        x[list(o.columns)].to_csv(path(dst), index=False)


# ----- training stages -----
def pairs():
    c9.both(["richmond"])


def second_method():
    c9.boosting()
    c9.groups()


def inputs():
    inputs_mod.inputs(["richmond"])


def per_plc():
    owner, res = plc_of(load_case("richmond")[1]), {}
    for ver in r.VERSIONS:
        X, y = ws.data("richmond", ver)
        groups, acc = X["plc_group"].astype(str).str.split("+"), {}
        for seed in SEEDS:
            p = c9.one_out("richmond", seed, ver, X, y)
            for plc, (_, te) in r.folds(X, owner).items():
                first = np.array([groups[i][0] == plc for i in te])
                q = {m: np.where(first, p[f"{m}_first"][te], p[f"{m}_second"][te]) for m in r.MODELS}
                sub = X.iloc[te]
                a = acc.setdefault(plc, {"scenarios": int(sub["scenario"].nunique()), "pairs": len(te),
                                         "harmed": int(y[te].sum()), "ap": [], "rows": []})
                if y[te].min() == y[te].max():
                    continue                    # no harmed (or only harmed) areas: nothing to rank
                a["ap"].append([float(ap(y[te], q[m])) for m in r.MODELS])
                a["rows"].append(inputs_mod.gains_of(sub, y[te], q, c9.GAINS))
        res[ver] = {k: {**{x: v[x] for x in ("scenarios", "pairs", "harmed")},
                        "ap": dict(zip(r.MODELS, np.mean(v["ap"], axis=0).tolist())) if v["ap"] else None,
                        "gains": inputs_mod.collect(v["rows"]) if v["rows"] else None} for k, v in acc.items()}
    c9.dump({"richmond": res}, path("per_plc.json"))


def groupings():
    if GATE:
        for n in ("grouping_labels.csv", "grouping_areas.json"):
            shutil.copyfile(os.path.join(ORIGINAL["inputs_mod"], n), path(n))
    inputs_mod.groupings()


def steps():
    """5 and 1 min steps against the new 10 min labels; the 10 min rows were trained before."""
    tstep.FINER_ROWS, tstep.ROWS = path("rows.csv"), path("rows_1min.csv")
    sets, owner, seen = tstep.label_sets(), plc_of(load_case("richmond")[1]), {}
    f, g = path("seeds.json"), path("definitions.json")
    res = load_json(f) if os.path.exists(f) else {}
    done = load_json(os.path.join(press.OUT, "seeds.json"))
    for ver in r.VERSIONS:
        for seed in SEEDS:
            res[f"stored|{ver}|{seed}"] = done[f"consistent|{ver}|{seed}"]
    for name, X in sets.items():
        tstep.seeds_for(name, X, owner, res, f, SEEDS, seen)
    dres = load_json(g) if os.path.exists(g) else {}
    for step in tstep.STEP:
        for ver in r.VERSIONS:
            tstep.definitions(f"{step}|{ver}", sets[f"{step}|{ver}"], owner, dres, g)
    if not TRIAL:
        tstep.summary()
        os.replace(path("summary.json"), path("steps_summary.json"))
    inputs_mod.timestep()


# ----- no training or one small training -----
def resampling():
    import paper_checks as pc
    from single_plc import analyse
    pc.PAIRS = {**pc.PAIRS, "graph_over_local": ("graph", "local")}
    res = {}
    for ver in r.VERSIONS:
        X, y = ws.data("richmond", ver)
        preds = [c9.stored("richmond", seed, ver, y) for seed in SEEDS]
        n = c9.n_plcs(X)
        res[ver] = {}
        for part, m in (("main", n > 0), ("one_plc", n == 1), ("two_plcs", n == 2)):
            Z = X[m].reset_index(drop=True)
            sc = {k: preds[0][k][m] for k in (*r.MODELS, "rule")}
            res[ver][part] = {**pc.summary(Z, sc), **{u: pc.gains(Z, sc, c) for u, c in
                              (("by_scenario", "scenario"), ("by_change", "change_id"), ("by_plc_group", "plc_group"))}}
            if not GATE:
                res[ver][part]["seeds"] = analyse(Z, y[m], [{k: p[k][m] for k in (*r.MODELS, "rule")} for p in preds])
    c9.dump(res, path("resampling.json"))


def known():
    """Known controllers: five folds over whole controller changes, seed 0."""
    res = {}
    for ver in r.VERSIONS:
        X, _ = ws.data("richmond", ver)
        p = evaluate_feature_sets.scores(X, list(GroupKFold(n_splits=5).split(X, groups=X["change_id"])))
        em = evaluate_feature_sets.emergent_mask(X)
        res[ver] = {"metrics": evaluate_feature_sets.metric_block(X, p), "f1_emergent": evaluate_feature_sets.recall_at_best_f1(X, p, em),
                    "n_emergent_pairs": int(em.sum()),
                    "delta_ap": {f"graph_dyn-{b}": evaluate_feature_sets.boot_diff(X, p, "graph_dyn", b)
                                 for b in ("local", "graph", "reach", "static_v2")}}
    c9.dump(res, path("known.json"))


def summary():
    res = {"both_unseen": c9.sum_both("richmond"), "boosting": c9.sum_boosting("richmond"),
           "groups": c9.sum_groups("richmond")}
    if not GATE:
        res["top_ranks"] = c9.sum_top("richmond")
    c9.dump(res, path("summary.json"))
    if GATE:
        compare()


# ----- gate -----
def leaves(new, ref, where=""):
    """Largest gap over every seed-0 interval found in both results."""
    out = []
    if isinstance(new, dict) and isinstance(ref, dict):
        if "per_seed" in new and "per_seed" in ref:
            return [(max(abs(a - b) for a, b in zip(new["per_seed"][0], ref["per_seed"][0])), where)]
        if {"mean", "lo", "hi"} <= set(new):
            return [(max(abs(new[k] - ref[k]) for k in ("mean", "lo", "hi")), where)]
        for k in set(new) & set(ref):
            out += leaves(new[k], ref[k], f"{where}/{k}")
    elif isinstance(new, list) and isinstance(ref, list) and new and isinstance(new[0], float):
        out = [(max(abs(a - b) for a, b in zip(new, ref)), where)]
    return out


def compare():
    old_further, old_inputs, res = load_json(os.path.join(ORIGINAL["further"], "summary.json")), ORIGINAL["inputs_mod"], {}
    new = load_json(path("summary.json"))
    checks = {k: (new[k], old_further[k]["richmond"], 1e-6) for k in ("both_unseen", "boosting", "groups")}
    for n in ("inputs_richmond", "groupings", "per_plc"):
        a, b = load_json(path(n + ".json")), load_json(os.path.join(old_inputs, n + ".json"))
        checks[n] = (a, b, 1e-6)
    pcs = load_json(os.path.join(r.ROOT, "results", "paper_checks", "richmond.json"))
    checks["resampling"] = ({v: x["main"] for v, x in load_json(path("resampling.json")).items()},
                            {v: x["main"] for v, x in pcs.items()}, 0.00051)
    k = load_json(path("known.json"))
    for ver, f in (("all", "metrics.json"), ("without_flagged", "metrics_excl_unbal.json")):
        ref = load_json(os.path.join(r.ROOT, "results", "richmond_labels", f))["grouped_cv"]
        checks["known " + ver] = ({"delta_ap": k[ver]["delta_ap"]}, {"delta_ap": ref["delta_ap"]}, 0.00051)
        a, b = ({m: v["ap"] for m, v in x["metrics"].items() if "ap" in v} for x in (k[ver], ref))
        assert a and set(a) == set(b) and max(abs(a[m] - b[m]) for m in a) < 0.00051, ("known controllers", ver)
    ok = True
    for name, (a, b, tol) in checks.items():
        gaps = sorted((g for g in leaves(a, b) if "/ap/" not in g[1] and not g[1].endswith("/ap")), reverse=True)
        good = bool(gaps) and gaps[0][0] <= tol
        ok &= good
        res[name] = {"values": len(gaps), "largest_gap": gaps[0][0] if gaps else None, "passed": good}
        print(f"[gate] {name}: {res[name]}" + ("" if good else f" at {gaps[0][1] if gaps else 'no value'}"), flush=True)
    c9.dump(res, path("gate.json"))
    assert ok, "gate not passed"


if __name__ == "__main__":
    setup()
    if not GATE and not TRIAL and set(STAGES) - {"group_labels", "step_labels"}:
        g = os.path.join(OUT_ROOT, "gate", "gate.json")
        assert os.path.exists(g) and all(v["passed"] for v in load_json(g).values()), "run the gate first"
    for stage in STAGES:
        t = time.time()
        {f.__name__: f for f in (group_labels, step_labels, pairs, second_method, inputs, per_plc, groupings, steps,
                                 resampling, known, summary)}[stage]()
        print(f"[done] {stage}: {time.time() - t:.0f} s", flush=True)
