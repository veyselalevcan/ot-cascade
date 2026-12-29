"""Four short Richmond checks.

  python analysis/matching_step_checks.py rule            ten-seed gain over the rule-based score, stored predictions
  python analysis/matching_step_checks.py baselines       attack-free runs at 5 and 1 min
  python analysis/matching_step_checks.py steps [--trial] finer-step labels with inputs from the same step
  python analysis/matching_step_checks.py contradiction   shortages reported at sufficient pressure, step by step

Writes only to results/matching_step_checks. A stopped run resumes.
"""
import os
import sys
import time

STAGE, TRIAL = sys.argv[1], "--trial" in sys.argv
sys.argv = sys.argv[:1]                        # the reused modules read sys.argv
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import pressure_rule_analyses as m  # noqa: E402

r, ws, fs, tstep, c9, hl = m.r, m.ws, m.fs, m.tstep, m.c9, m.hl
OUT = os.path.join(r.ROOT, "results", "matching_step_checks")
PKL = ("baseline_flow", "baseline_level", "expected_demand")
STEP = tstep.STEP


def path(name):
    return os.path.join(OUT, name)


def rule():
    m.setup()
    tstep.OUT = m.MAIN
    ref = m.load_json(os.path.join(m.MAIN, "seeds.json"))
    keep, res = ws.GAINS, {}
    ws.GAINS = {"over_rule": ("graph_dyn", "rule"), "over_local": ("graph_dyn", "local")}
    for ver in r.VERSIONS:
        X, y = ws.data("richmond", ver)
        rows = []
        for seed in m.SEEDS:
            p = c9.read(m.path(f"preds_richmond_{seed}_{ver}.npz"))
            assert (p["y"] == y).all()
            g = ws.boot_gains(X["scenario"].astype(str).to_numpy(dtype=str), y,
                              {k: p[k] for k in ("graph_dyn", "local", "rule")})
            old = ref[f"stored|{ver}|{seed}"]["scenario"]["over_local"]
            gap = max(abs(g["over_local"][k] - old[k]) for k in ("mean", "lo", "hi"))
            assert gap < 0.0005, ("stored gain not reproduced", ver, seed, gap)
            rows.append(g["over_rule"])
        res[ver] = {"mean": float(np.mean([x["mean"] for x in rows])), "lowest_lo": min(x["lo"] for x in rows),
                    "seeds_above_zero": sum(x["lo"] > 0 for x in rows), "per_seed": rows}
        print(ver, {k: v for k, v in res[ver].items() if k != "per_seed"}, flush=True)
    ws.GAINS = keep
    c9.dump(res, path("rule.json"))


def baselines():
    for step, code in STEP.items():
        d = path(f"base_{step}")
        if all(os.path.exists(os.path.join(d, n + ".pkl")) for n in PKL):
            continue
        t0 = time.time()
        eng, _, flag = fs.build(code)
        assert not flag, "attack-free run is flagged"
        os.makedirs(d, exist_ok=True)
        for n, v in zip(PKL, (eng.baseline["flow"], eng.baseline["level"], eng._expected)):
            v.to_pickle(os.path.join(d, n + ".pkl"))
        print(f"[{step}] attack-free run saved, {len(eng.baseline['flow'])} rows, {time.time() - t0:.0f} s", flush=True)
        del eng


def inputs_from(X, folder):
    """The model inputs of X, computed again from the attack-free run in the given folder."""
    old = c9.INPUTS["richmond"]
    c9.INPUTS["richmond"] = folder
    try:
        fb = c9.builder("richmond")
    finally:
        c9.INPUTS["richmond"] = old
    rows = []
    for sc, acts, kind, h in X.drop_duplicates("scenario")[["scenario", "actuators", "kind", "l_start_h"]].values:
        rows += [{"scenario": sc, **x} for x in fb.scenario_features(str(acts).split("+"), kind, h)]
    F = X[tstep.KEY].merge(pd.DataFrame(rows), on=tstep.KEY, how="left", validate="one_to_one")
    cols = [c for c in F.columns if c[:2] in ("l_", "f_", "g_")]
    assert F[cols].notna().all().all() and set(cols) <= set(X.columns), set(cols) - set(X.columns)
    return F[cols]


def steps():
    m.setup()
    X0 = r.load("richmond")
    F = inputs_from(X0, c9.INPUTS["richmond"])
    gap = float(np.abs(F.values.astype(float) - X0[F.columns].values.astype(float)).max())
    same = (F.values.astype("float32") == X0[F.columns].values.astype("float32")).all()   # the forest reads float32
    assert same, ("stored inputs not reproduced", gap)
    print(f"[gate] {F.shape[1]} stored inputs reproduced, largest gap {gap:.1e}", flush=True)
    tstep.FINER_ROWS, tstep.ROWS = m.path("rows.csv"), m.path("rows_1min.csv")
    sets, owner = tstep.label_sets(), m.plc_of(m.load_case("richmond")[1])
    out = path("trial" if TRIAL else "steps")
    os.makedirs(out, exist_ok=True)
    tstep.OUT = out
    f, moved = os.path.join(out, "seeds.json"), {}
    res = m.load_json(f) if os.path.exists(f) else {}
    for step in STEP:
        G = pd.concat([X0[tstep.KEY], inputs_from(X0, os.path.join("matching_step_checks", f"base_{step}"))], axis=1)
        a, b = G.drop(columns=tstep.KEY).astype(float), X0[F.columns].astype(float)
        moved[step] = {c: {"changed": int((np.abs(a[c] - b[c]) > 1e-6 * (1 + b[c].abs())).sum()),
                           "largest": float((a[c] - b[c]).abs().max()),
                           "rank_corr": float(a[c].corr(b[c], method="spearman"))}
                       for c in F.columns if not np.allclose(a[c], b[c], rtol=1e-6, atol=1e-6)}
        for ver in r.VERSIONS:
            name = f"{step}|{ver}"
            X = sets[name]
            new = X[tstep.KEY].merge(G, on=tstep.KEY, how="left", validate="one_to_one")
            X = X.copy()
            X[F.columns] = new[F.columns].values
            tstep.seeds_for(name, X, owner, res, f, [0] if TRIAL else list(range(10)), {})
    c9.dump(moved, os.path.join(out, "inputs_moved.json"))


def contradiction():
    L = pd.read_csv(m.press.ROWS)
    d = L[(L["old_share90"] >= 0.05) & (L["share90"] < 0.05)]
    n = d.groupby("scenario").size().reset_index(name="n").sort_values(["n", "scenario"], ascending=[False, True])
    ids, rows = list(n["scenario"][:4]), []
    for name in ("main", "tight", "5min"):
        if name == "main" or name == "5min":
            eng, scs = (hl.build("richmond", "strict_15min") if name == "main" else fs.build("fine_5min")[:2])
        else:
            eng, scs = hl.build("richmond", "strict_15min")
            h = eng.base_wn.options.hydraulic
            before = h.accuracy
            h.accuracy = 1e-6
            eng._expected = None
            eng.baseline = eng._simulate([hl.Segment(0, hl.INF, eng.nominal)])
            print(f"accuracy {before} -> {h.accuracy}, attack-free flagged {eng.last_unbalanced}", flush=True)
        sh = hl.Shares(eng)
        js, exp = sh.js, sh.exp
        b = sh._under(eng.baseline, 0.9) & (eng.baseline["pressure"][js] >= 15)
        for sid in ids:
            t0 = time.time()
            run, _ = sh.run(scs[sid])
            after = exp.index >= scs[sid].start_s
            under = sh._under(run, 0.9)[after]
            p, got = run["pressure"][js][after], run["demand"][js][after].clip(lower=0)
            hit = under & (p >= 15)
            ratio = (got / exp[after]).where(hit).stack()
            per_step = hit.sum(axis=1)
            rows.append({"solver": name, "scenario": sid, "under": int(under.values.sum()),
                         "contradictory": int(hit.values.sum()), "in_attack_free_run_too": int((hit & b[after]).values.sum()),
                         "attack_free_total": int(b.values.sum()), "junctions": int(hit.any().sum()),
                         "hours_with_any": int((per_step > 0).sum()), "max_in_one_hour": int(per_step.max()),
                         "supplied_share_quartiles": [round(float(x), 3) for x in ratio.quantile([0, .25, .5, .75, 1])] if len(ratio) else None,
                         "pressure_median": round(float(p.where(hit).stack().median()), 1) if len(ratio) else None,
                         "neg_pressure_steps": int((run["pressure"][js][after] < 0).values.sum()),
                         "example": [[int(i[0] / 3600), i[1], round(float(p.loc[i]), 1), round(float(ratio.loc[i]), 3)]
                                     for i in list(ratio.index[:4])],
                         "flag": int(eng.last_unbalanced), "secs": round(time.time() - t0, 1)})
            print(rows[-1], flush=True)
            c9.dump(rows, path("contradiction.json"))
        del eng, sh


def summary():
    """Ten-seed means and the reading words, next to the values obtained with the 15 min inputs."""
    S = m.load_json(os.path.join(path("steps"), "seeds.json"))
    old = m.load_json(os.path.join(m.MAIN, "steps_summary.json"))
    assert len(S) == 40, len(S)
    out = {"sets": {}, "verdicts": {}, "verdicts_15min_inputs": old["verdicts"]}
    for step in STEP:
        rows = {v: [S[f"{step}|{v}|{i}"] for i in range(10)] for v in r.VERSIONS}
        for v in r.VERSIONS:
            o = out["sets"][f"{step}|{v}"] = {k: rows[v][0][k] for k in ("scenarios", "pairs", "harmed")}
            o["ap"] = {k: round(float(np.mean([x["ap"][k] for x in rows[v]])), 4) for k in rows[v][0]["ap"]}
            for unit in ("scenario", "plc_group", "1_plc", "2_plc"):
                o[unit] = {g: tstep.spread(rows[v], g, unit) for g in tstep.GAINS}
            q = old["sets"][f"{step}|{v}"]
            assert q["harmed"] == o["harmed"]
            print(step, v, o["harmed"], o["ap"], "| before", q["ap"])
            for unit in ("scenario", "plc_group"):
                for g in tstep.GAINS:
                    a, b = o[unit][g], q[unit][g]
                    print(f"  {unit:9s} {g:18s} {a['mean']:+.4f} ({a['min']:+.4f} to {a['max']:+.4f}) lo {a['lowest_lo']:+.4f}"
                          f" n {a['seeds_above_zero']:2d} | before {b['mean']:+.4f} n {b['seeds_above_zero']}")
        for g in tstep.GAINS:
            w = {v: tstep.judge(rows[v], g) for v in r.VERSIONS}
            w["result"] = min(w.values(), key=tstep.RANK.index)
            out["verdicts"][f"{step}|{g}"] = w
            print(" ", step, g, w, "| before", old["verdicts"].get(f"{step}|{g}", {}).get("result"))
    c9.dump(out, path("steps_summary.json"))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    t = time.time()
    {f.__name__: f for f in (rule, baselines, steps, summary, contradiction)}[STAGE]()
    print(f"[done] {STAGE}: {time.time() - t:.0f} s", flush=True)
