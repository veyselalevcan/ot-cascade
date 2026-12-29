"""Richmond gains with contradictory simulator steps ignored.

  python analysis/pressure_rule.py labels     simulate again and score with both rules
  python analysis/pressure_rule.py evaluate   check of the stored gains, then ten seeds and other definitions
  python analysis/pressure_rule.py summary    verdicts and correlations from the stored results

A junction-step with a pressure of 15 m or more does not count as under-served. Only labels change.
Everything is saved per item in results/pressure_rule, so a stopped run resumes.
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

import harm_definition_eval as r  # noqa: E402
import harm_definition_labels as hl  # noqa: E402
import ten_seeds as s  # noqa: E402
import label_timestep as tstep  # noqa: E402
from otc.cases import load_case  # noqa: E402
from otc.plant import plc_of  # noqa: E402

OUT = os.path.join(r.ROOT, "results", "pressure_rule")
ROWS = os.path.join(OUT, "labels.csv")
FULL_P = 15.0
LONG = 5                                  # steps; pairs kept as harmed in the sensitivity case
KEY, SHARES = tstep.KEY, tstep.SHARES
NEW = ["consistent", "long_kept"]
tstep.GAINS["graph_over_local"] = ("graph", "local")


class Consistent(hl.Shares):
    """Same shares, but a junction with enough pressure for full demand is never under-served."""

    def _under(self, run, level):
        return super()._under(run, level) & (run["pressure"][self.js] < FULL_P)


def steps_harmed(shares, run, start_s):
    """area -> number of steps harmed after the start of the attack, with the original scoring."""
    under = shares._under(run, hl.REF_LEVEL) & ~shares.base[hl.REF_LEVEL]
    under = under[under.index >= start_s]
    return {a: int((under[js].mean(axis=1) >= hl.REF_SHARE).sum()) for a, js in shares.eng.areas.items()}


def labels():
    use = hl.solver_settings("richmond")
    done = set(tstep.read(ROWS)["scenario"]) if os.path.exists(ROWS) else set()
    todo = [i for i in use if i not in done]
    if todo:
        eng, scs = hl.build("richmond", "strict_15min")
        old, new = hl.Shares(eng), Consistent(eng)
        t0 = time.time()
        for n, sid in enumerate(todo, 1):
            tstep.disk_check()
            run, a = old.run(scs[sid])
            flag, steps = int(eng.last_unbalanced), steps_harmed(old, run, scs[sid].start_s)
            b = new.table(run, scs[sid].start_s)
            pd.DataFrame([{"scenario": sid, "area": k, **{"old_" + c: a[k][c] for c in SHARES},
                           "old_tth": a[k]["tth_ref_min"], "old_steps": steps[k], **{c: b[k][c] for c in SHARES},
                           "tth": b[k]["tth_ref_min"], "unbalanced": flag} for k in sorted(a)]
                         ).to_csv(ROWS, mode="a", header=not os.path.exists(ROWS), index=False)
            if n % 20 == 0:
                print(f"[labels] {n}/{len(todo)}, {time.time()-t0:.0f} s", flush=True)
    gate_labels()
    print("[done] labels", flush=True)


def joined():
    """Stored data in stored order, with the new columns."""
    X0, L = r.load("richmond"), tstep.read(ROWS)
    assert len(L) == len(X0) and not L.duplicated(KEY).any(), len(L)
    L = L.rename(columns={**{c: "new_" + c for c in SHARES}, "unbalanced": "new_flag"})
    X = X0.merge(L, on=KEY, how="left", validate="one_to_one")
    assert (X[KEY].values == X0[KEY].values).all() and X["new_share90"].notna().all()
    return X0, X


def gate_labels():
    X0, X = joined()
    for c in SHARES:
        d = (X[c] - X["old_" + c]).abs().max()
        assert d < 1e-9, ("stored shares not reproduced", c, d)
    assert (X["old_tth"].fillna(-1) == X["tth_min"].fillna(-1)).all(), "stored time to harm not reproduced"
    assert (X["unbalanced"] == X["new_flag"]).all(), "different scenarios flagged"
    n_flag = X[X["new_flag"] == 1]["scenario"].nunique()
    pairs = {k: set(map(tuple, X[X[c] >= 0.05][KEY].values))
             for k, c in (("engine", "old_share90"), ("consistent", "new_share90"))}
    for k, n in (("engine", 349), ("consistent", 278)):
        assert len(pairs[k]) == n, (k, len(pairs[k]))
    assert n_flag == 8, n_flag
    print("[gate] stored shares, 349 pairs, time to harm, 8 flagged scenarios and 278 new pairs match", flush=True)
    return pairs


def label_sets():
    pairs = gate_labels()
    X0, X = joined()
    steps = X.set_index(KEY)["old_steps"].to_dict()
    long_ = {k for k in pairs["engine"] - pairs["consistent"] if steps[k] >= LONG}
    assert len(long_) == 11, len(long_)
    keep = np.array([tuple(k) in long_ for k in X[KEY].values])
    out = {"stored": X0}
    for name in NEW:
        Y = X0.copy()
        for c in SHARES:
            Y[c] = np.where(keep & (name == "long_kept"), X["old_" + c], X["new_" + c])
        out[name] = Y
    return {f"{n}|{v}": r.version(Y, v).reset_index(drop=True) for n, Y in out.items() for v in r.VERSIONS}


def load(name):
    p = os.path.join(OUT, name)
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else {}


def evaluate():
    tstep.OUT = OUT                          # predictions and results go to the new folder
    sets, res, seen = label_sets(), load("seeds.json"), {}
    owner, path = plc_of(load_case("richmond")[1]), os.path.join(OUT, "seeds.json")
    for v in r.VERSIONS:
        tstep.seeds_for(f"stored|{v}", sets[f"stored|{v}"], owner, res, path, s.SEEDS, seen)
    print("[gate] stored gains reproduced", flush=True)
    for name in NEW:
        for v in r.VERSIONS:
            tstep.seeds_for(f"{name}|{v}", sets[f"{name}|{v}"], owner, res, path, s.SEEDS, seen)
    dres = load("definitions.json")
    for v in r.VERSIONS:
        tstep.definitions(f"consistent|{v}", sets[f"consistent|{v}"], owner, dres, os.path.join(OUT, "definitions.json"))
    summary()
    print("[done] evaluate", flush=True)


def summary():
    S, D, out = load("seeds.json"), load("definitions.json"), {"sets": {}, "verdicts": {}, "definitions": {}, "buffer": {}}
    for name in ["stored"] + NEW:
        rows = {v: [S[f"{name}|{v}|{i}"] for i in s.SEEDS] for v in r.VERSIONS}
        for v in r.VERSIONS:
            a = rows[v][0]
            o = {k: a[k] for k in ("scenarios", "pairs", "harmed", "plcs_with_harm")}
            o["ap"] = {k: round(float(np.mean([x["ap"][k] for x in rows[v]])), 4) for k in a["ap"]}
            o["ap_seed0"] = {k: round(x, 4) for k, x in a["ap"].items()}
            for unit in ("scenario", "plc_group", "1_plc", "2_plc"):
                o[unit] = {g: tstep.spread(rows[v], g, unit) for g in tstep.GAINS}
            o["seed0"] = {u: {g: {q: round(a[u][g][q], 4) for q in ("mean", "lo", "hi")} for g in tstep.GAINS}
                          for u in ("scenario", "plc_group")}
            out["sets"][f"{name}|{v}"] = o
        for g in tstep.GAINS:
            w = {v: tstep.judge(rows[v], g) for v in r.VERSIONS}
            out["verdicts"][f"{name}|{g}"] = {**w, "result": min(w.values(), key=tstep.RANK.index)}
    for c, g in (("A", "over_local"), ("B", "over_graph")):
        w = {v: r.verdict([D[f"consistent|{v}|{q}/{t}"] for q, t in r.CELLS if (q, t) != r.REF], c)
             for v in r.VERSIONS}
        out["definitions"][g] = {**w, "result": r.weaker(list(w.values()))}
    _, X = joined()
    for v in r.VERSIONS:
        Y = X if v == "all" else X[~X["scenario"].isin(X[X["new_flag"] == 1]["scenario"])]
        for k, c in (("stored", "tth_min"), ("consistent", "tth")):
            h = Y[Y[c].notna()]
            out["buffer"][f"{k}|{v}"] = {"n": len(h), "rho": round(float(spearmanr(h["g_buffer_h"], h[c])[0]), 3)}
    tstep.save(os.path.join(OUT, "summary.json"), out)
    for k, o in out["sets"].items():
        print(f"\n{k}: {o['harmed']} of {o['pairs']} harmed, AP {o['ap']}, seed 0 {o['ap_seed0']}")
        print("  seed 0: " + "; ".join(f"{g} {x['mean']:+.3f} [{x['lo']:+.4f}, {x['hi']:+.3f}]"
                                       for g, x in o["seed0"]["scenario"].items()))
        for unit in ("scenario", "plc_group"):
            print(f"  {unit}: " + "; ".join(f"{g} {x['mean']:+.3f} ({x['seeds_above_zero']}/10)"
                                            for g, x in o[unit].items()))
    print(json.dumps({k: out[k] for k in ("verdicts", "definitions", "buffer")}, indent=1))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    {"labels": labels, "evaluate": evaluate, "summary": summary}[sys.argv[1]]()
