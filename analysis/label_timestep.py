"""Richmond gains with labels from the 5 min and 1 min hydraulic steps.

  python analysis/label_timestep.py --trial     2 missing 1 min scenarios and the seed 0 reproduction check
  python analysis/label_timestep.py             solve the rest, full reproduction check, evaluation, verdicts
  python analysis/label_timestep.py --summary   verdicts only, from the stored results

Only the labels change. No gain on new labels is computed before the check passes for all ten seeds.
Everything is saved per item in results/label_timestep, so a stopped run resumes. Stored results are only read.
"""
import gc
import json
import os
import shutil
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import average_precision_score as ap  # noqa: E402

import evaluate_feature_sets  # noqa: E402
import harm_definition_eval as r  # noqa: E402
import ten_seeds as s  # noqa: E402
import without_score as ws  # noqa: E402
import richmond_finer_steps as fs  # noqa: E402
from otc.cases import load_case  # noqa: E402
from otc.plant import plc_of  # noqa: E402

OUT = os.path.join(r.ROOT, "results", "label_timestep")
ROWS = os.path.join(OUT, "rows_1min.csv")
FINER_ROWS = os.path.join(r.ROOT, "results", "richmond_finer_steps", "rows.csv")
STEP = {"5min": "fine_5min", "1min": "finer_1min"}
SHARES = ["share80", "share90", "share95"]
GAINS = {"over_local": ("graph_dyn", "local"), "over_graph": ("graph_dyn", "graph"),
         "noscore_over_local": ("new", "local"), "noscore_over_graph": ("new", "graph")}
ws.GAINS = GAINS                          # boot_gains reads the module's table
RANK = ["Does not hold", "Mostly holds", "Holds"]
KEY = ["scenario", "area"]


def read(path):
    return pd.read_csv(path, float_precision="round_trip")


def save(path, obj):
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)
    os.replace(path + ".tmp", path)


def disk_check():
    if shutil.disk_usage(r.ROOT).free < 1e9:
        sys.exit("STOP: less than 1 GB free on the project drive")


# ---------- 1 min labels ----------
def solve(trial):
    old = read(FINER_ROWS)
    finer_rows = old[old["step"] == "finer_1min"]
    have = set(finer_rows["scenario"])
    todo = sorted(set(r.load("richmond")["scenario"]) - have)
    assert (len(have), len(todo)) == (39, 97)
    if trial:
        todo = todo[:2]
    done = set(read(ROWS)["scenario"]) if os.path.exists(ROWS) else set()
    todo = [x for x in todo if x not in done]
    if not todo:
        print("[solve] nothing to do", flush=True)
        return
    t0 = time.time()
    eng, scs, base_flag = fs.build("finer_1min")
    assert not base_flag, "attack-free run is flagged"
    sh = fs.hl.Shares(eng)
    # one stored control must come out identical, so both sources can be joined
    probe = sorted(finer_rows[finer_rows["group"] == "control"]["scenario"].unique())[0]
    _, table = sh.run(scs[probe])
    for _, x in finer_rows[finer_rows["scenario"] == probe].iterrows():
        assert all(abs(table[x["area"]][c] - x[c]) < 1e-9 for c in SHARES), ("stored 1 min row differs", probe)
    print(f"[solve] setup {time.time()-t0:.1f} s, stored control reproduced, {len(todo)} to solve", flush=True)
    for sid in todo:
        disk_check()
        t1 = time.time()
        _, table = sh.run(scs[sid])
        secs = time.time() - t1
        pd.DataFrame([{"scenario": sid, "area": a, **{c: table[a][c] for c in fs.COLS},
                       "unbalanced": int(eng.last_unbalanced), "over_limit": int(secs > fs.LIMIT_S["finer_1min"]),
                       "secs": round(secs, 2)} for a in sorted(table)]
                     ).to_csv(ROWS, mode="a", header=not os.path.exists(ROWS), index=False)
    print(f"[solve] done in {time.time()-t0:.0f} s", flush=True)
    del eng, sh, scs
    gc.collect()


# ---------- label sets ----------
def label_sets(steps=("5min", "1min")):
    """name -> data with that label source and scenario set."""
    X0 = r.load("richmond")
    out = {"stored|all": r.version(X0, "all"), "stored|without_flagged": r.version(X0, "without_flagged")}
    step_rows = read(FINER_ROWS)
    for step in steps:
        L = step_rows[step_rows["step"] == STEP[step]]
        if step == "1min":
            L = pd.concat([L, read(ROWS)], ignore_index=True)
        assert len(L) == len(X0) and not L.duplicated(KEY).any(), (step, len(L))
        L = L[KEY + SHARES + ["unbalanced", "over_limit"]].rename(columns={"unbalanced": "new_flag"})
        X = X0.rename(columns={c: "old_" + c for c in SHARES}).merge(L, on=KEY, how="left", validate="one_to_one")
        assert X["share90"].notna().all() and (X[KEY].values == X0[KEY].values).all()
        late = X.groupby("scenario")["over_limit"].transform("max") == 1
        flag = X[["unbalanced", "new_flag"]].max(axis=1).groupby(X["scenario"]).transform("max") == 1
        old = X0[~(late | flag)].reset_index(drop=True)
        X = X[list(X0.columns)]           # same columns and row order as the stored data
        out[f"{step}|all"] = X[~late].reset_index(drop=True)
        out[f"{step}|without_flagged"] = X[~(late | flag)].reset_index(drop=True)
        out[f"stored on {step} set|without_flagged"] = old
        print(f"[labels] {step}: over limit {sorted(X0[late]['scenario'].unique())}, reduced set "
              f"{old['scenario'].nunique()} scenarios, {len(old)} pairs", flush=True)
    return out


# ---------- evaluation ----------
def evaluate(X, y, splits, seed, noscore=True):
    sets = evaluate_feature_sets.feature_sets(X.columns)
    p = {k: ws.train(X, sets[k], splits, seed) for k in r.MODELS}
    if noscore:
        feats = [c for c in sets["graph_dyn"] if c != "g_m4a"]
        assert len(feats) == len(sets["graph_dyn"]) - 1
        p["new"] = ws.train(X, feats, splits, seed)
    return p


def boot(X, y, p, unit="scenario", mask=None):
    m = np.ones(len(X), bool) if mask is None else mask
    keep = {k: v for k, v in GAINS.items() if v[0] in p}
    ws.GAINS = keep
    out = ws.boot_gains(X[unit].astype(str).to_numpy(dtype=str)[m], y[m], {k: v[m] for k, v in p.items()})
    ws.GAINS = GAINS
    return out


def usable(y, splits):
    n = sum(int(y[te].sum() > 0) for _, te in splits.values())
    return n, bool(y.sum() >= r.MIN_PAIRS and n >= r.MIN_PLCS)


def signature(X, y):
    return "\n".join(X["scenario"] + "/" + X["area"]) + "".join(map(str, y))


def check_seed(name, seed, row):
    """Stored labels must give the stored gains to three decimals."""
    ver = name.split("|")[1]
    a = json.load(open(os.path.join(s.OUT, "richmond.json"), encoding="utf-8"))[f"{seed}|{ver}"]
    b = json.load(open(os.path.join(ws.OUT, "richmond.json"), encoding="utf-8"))[f"{seed}|{ver}"]
    worst = 0
    for unit in ("scenario", "plc_group"):
        ref = {"over_local": a[unit]["over_local"], "over_graph": a[unit]["over_graph"],
               "noscore_over_local": b[unit]["A_over_local"], "noscore_over_graph": b[unit]["B_over_graph"]}
        worst = max([worst] + [abs(row[unit][k][q] - ref[k][q]) for k in ref for q in ("mean", "lo", "hi")])
    if worst >= 0.0005:
        sys.exit(f"STOP: stored gains not reproduced, {name} seed {seed}, largest difference {worst:.6f}")
    return worst


def seeds_for(name, X, owner, res, path, seeds, seen):
    y = (X["share90"] >= 0.05).astype(int).values
    X["affected"] = y
    splits = r.folds(X, owner)
    n_plc, ok = usable(y, splits)
    plcs = X["plc_group"].str.count(r"\+").values + 1
    for seed in seeds:
        key = f"{name}|{seed}"
        if key not in res:
            disk_check()
            t0 = time.time()
            row = {"scenarios": int(X["scenario"].nunique()), "pairs": len(X), "harmed": int(y.sum()),
                   "plcs_with_harm": n_plc, "usable": ok}
            twin = seen.get((signature(X, y), seed))
            if twin:
                row = {**res[twin], "same_as": twin}
            elif ok:
                p = evaluate(X, y, splits, seed)
                row["ap"] = {k: float(ap(y, v)) for k, v in p.items()}
                row["scenario"], row["plc_group"] = boot(X, y, p), boot(X, y, p, "plc_group")
                for n in (1, 2):
                    row[f"{n}_plc"] = boot(X, y, p, mask=plcs == n)
                np.savez_compressed(os.path.join(OUT, f"preds_{name.replace('|', '_').replace(' ', '_')}_{seed}.npz"),
                                    y=y, **p)
            row["secs"] = round(time.time() - t0, 1)
            if name in ("stored|all", "stored|without_flagged"):
                row["largest_difference"] = check_seed(name, seed, row)
            res[key] = row
            save(path, res)
            print(f"[seeds] {key} done ({row['secs']} s)" + (f", largest difference {row['largest_difference']:.6f}"
                  if "largest_difference" in row else ""), flush=True)
        seen.setdefault((signature(X, y), seed), key)


def definitions(name, X, owner, res, path):
    trained = {}
    for q, c in r.CELLS:
        key = f"{name}|{q}/{c}"
        y = (X[f"share{q}"] >= c / 100).astype(int).values
        sig = y.tobytes()
        if key not in res:
            disk_check()
            t0 = time.time()
            X["affected"] = y
            splits = r.folds(X, owner)
            n_plc, ok = usable(y, splits)
            row = {"harmed": int(y.sum()), "plcs_with_harm": n_plc, "usable": ok}
            if sig in trained:
                row = {**res[trained[sig]], "same_as": trained[sig]}
            elif ok:
                g = boot(X, y, evaluate(X, y, splits, 0, noscore=False))
                row["A"], row["B"] = ({k: round(v, 3) for k, v in g[n].items()} for n in ("over_local", "over_graph"))
            row["secs"] = round(time.time() - t0, 1)
            res[key] = row
            save(path, res)
            print(f"[definitions] {key} done ({row['secs']} s)", flush=True)
        trained.setdefault(sig, key)


# ---------- fixed rules ----------
def judge(rows, gain, unit="scenario"):
    if not all(x["usable"] for x in rows):
        return "Not assessable"
    g = [x[unit][gain] for x in rows]
    above = sum(v["lo"] > 0 for v in g)
    if above == len(g):
        return "Holds"
    return "Mostly holds" if all(v["mean"] > 0 for v in g) and above >= 5 else "Does not hold"


def spread(rows, gain, unit):
    g = [x[unit][gain] for x in rows]
    m = [v["mean"] for v in g]
    return {"mean": round(float(np.mean(m)), 4), "min": round(min(m), 4), "max": round(max(m), 4),
            "lowest_lo": round(min(v["lo"] for v in g), 4), "seeds_above_zero": sum(v["lo"] > 0 for v in g)}


def summary():
    S = json.load(open(os.path.join(OUT, "seeds.json"), encoding="utf-8"))
    D = json.load(open(os.path.join(OUT, "definitions.json"), encoding="utf-8"))
    names = sorted({k.rsplit("|", 1)[0] for k in S})
    assert len(names) == 8 and len(S) == 80 and len(D) == 36, (names, len(S), len(D))
    out = {"sets": {}, "verdicts": {}, "definitions": {}}
    rows = {n: [S[f"{n}|{i}"] for i in s.SEEDS] for n in names}
    for n in names:
        a = rows[n][0]
        o = out["sets"][n] = {k: a[k] for k in ("scenarios", "pairs", "harmed", "plcs_with_harm", "usable")}
        if a["usable"]:
            o["ap"] = {k: round(float(np.mean([x["ap"][k] for x in rows[n]])), 4) for k in a["ap"]}
            for unit in ("scenario", "plc_group", "1_plc", "2_plc"):
                o[unit] = {g: spread(rows[n], g, unit) for g in GAINS}
    for step in STEP:
        for g in GAINS:
            v = {ver: judge(rows[f"{step}|{ver}"], g) for ver in r.VERSIONS}
            v["result"] = "Not assessable" if "Not assessable" in v.values() else min(v.values(), key=RANK.index)
            out["verdicts"][f"{step}|{g}"] = v
        for c, g in (("A", "over_local"), ("B", "over_graph")):
            v = {ver: r.verdict([D[f"{step}|{ver}|{q}/{t}"] for q, t in r.CELLS if (q, t) != r.REF], c)
                 for ver in r.VERSIONS}
            out["definitions"][f"{step}|{g}"] = {**v, "result": r.weaker(list(v.values()))}
    good = {k: [step for step in STEP if out["verdicts"][f"{step}|{k}"]["result"] in ("Holds", "Mostly holds")]
            for k in GAINS}
    out["steps_that_hold"] = good
    save(os.path.join(OUT, "summary.json"), out)
    for n in names:
        o = out["sets"][n]
        print(f"\n{n}: {o['scenarios']} scenarios, {o['pairs']} pairs, {o['harmed']} harmed")
        for unit in ("scenario", "plc_group", "1_plc", "2_plc"):
            if unit in o:
                print(f"  {unit}: " + "; ".join(f"{g} {v['mean']:+.3f} ({v['min']:+.3f} to {v['max']:+.3f}, lowest bound "
                      f"{v['lowest_lo']:+.3f}, {v['seeds_above_zero']}/10)" for g, v in o[unit].items()))
    print("\n" + json.dumps({k: out[k] for k in ("verdicts", "definitions", "steps_that_hold")}, indent=1))


def main(trial):
    os.makedirs(OUT, exist_ok=True)
    solve(trial)
    path = os.path.join(OUT, "seeds.json")
    res = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {}
    owner, seen = plc_of(load_case("richmond")[1]), {}
    sets = label_sets(()) if trial else label_sets()
    for name in ("stored|all", "stored|without_flagged"):
        seeds_for(name, sets[name], owner, res, path, [0] if trial else s.SEEDS, seen)
    print("[check] stored gains reproduced", flush=True)
    if trial:
        return
    for name in [n for n in sets if n not in ("stored|all", "stored|without_flagged")]:
        seeds_for(name, sets[name], owner, res, path, s.SEEDS, seen)
    dpath = os.path.join(OUT, "definitions.json")
    dres = json.load(open(dpath, encoding="utf-8")) if os.path.exists(dpath) else {}
    for step in STEP:
        for ver in r.VERSIONS:
            definitions(f"{step}|{ver}", sets[f"{step}|{ver}"], owner, dres, dpath)
    summary()


if __name__ == "__main__":
    if "--summary" in sys.argv:
        summary()
    else:
        main("--trial" in sys.argv)
