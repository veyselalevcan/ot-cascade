"""Solve the flagged C-Town scenarios again with stricter settings.

  python analysis/ctown_resolve.py --smoke     2 flagged and 2 control scenarios per rung -> results/ctown_resolved_smoke
  python analysis/ctown_resolve.py             all runs, then the criteria -> results/ctown_resolved/stage_a.json
  python analysis/ctown_resolve.py --apply     new labels, flags and features (only if the criteria pass)
  python analysis/ctown_resolve.py --evaluate  nine harm definitions on the new labels -> results/ctown_resolved/eval.json
"""
import json
import os
import shutil
import sys
import time

import pandas as pd

import harm_definition_eval as ev
import harm_definition_labels as hl
from otc.cases import load_case
from otc.engine import ConsequenceEngine
from otc.scenario_gen import generate

OUT = os.path.join(hl.ROOT, "results", "ctown_resolved")
OLD = os.path.join(hl.ROOT, "results", "harm_definitions_ctown", "shares.csv")
COLS = ["share80", "share90", "share95", "tth_ref_min"]


def build(rung):
    wn, plcs, areas, cfg = load_case("ctown")
    h = wn.options.hydraulic
    h.trials, h.damplimit, h.checkfreq, h.maxcheck = 1000, 0.1, 2, 20
    if rung == "strict_15min":
        wn.options.time.hydraulic_timestep = 60
        wn.options.time.report_timestep = 300
    eng = ConsequenceEngine(wn, plcs, horizon_h=hl.HORIZON_H, areas=areas)
    base_flag = bool(eng.last_unbalanced)
    acts = [a for p in plcs for a in p.get("actuators", [])]
    scs = generate(acts, eng.plc_of, eng.nominal, pair_sample=cfg["pair_sample"],
                   plc_pair_sample=cfg["plc_pair_sample"])
    return eng, {s.id: s for s in scs}, base_flag


def old_shares():
    return pd.read_csv(OLD, float_precision="round_trip")


def solve(smoke):
    out = OUT + ("_smoke" if smoke else "")
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, "rows.csv")
    flag = old_shares().groupby("scenario")["unbalanced"].max()
    flagged, control = sorted(flag[flag == 1].index), sorted(flag[flag == 0].index)
    assert (len(flagged), len(control)) == (18, 190)
    if smoke:
        flagged, control = flagged[:2], control[:2]
    for rung in ("strict", "strict_15min"):
        prev = pd.read_csv(path) if os.path.exists(path) else None
        done = set() if prev is None else set(prev[prev["rung"] == rung]["scenario"])
        todo = flagged
        if rung == "strict_15min" and not smoke:
            strict_rows = prev[(prev["rung"] == "strict") & (prev["group"] == "flagged")]
            todo = sorted(strict_rows[strict_rows["unbalanced"] == 1]["scenario"].unique())
        t0 = time.time()
        eng, scs, base_flag = build(rung)
        sh = hl.Shares(eng)
        print(f"[{rung}] setup {time.time()-t0:.1f} s, attack-free run flagged={base_flag}, "
              f"{len(todo)} flagged + {len(control)} control", flush=True)
        for sid in todo + control:
            if sid in done:
                continue
            if shutil.disk_usage(hl.ROOT).free < hl.MIN_DISK_GB * 1e9:
                sys.exit("STOP: less than 1 GB free on the project drive")
            t1 = time.time()
            _, table = sh.run(scs[sid])
            secs = time.time() - t1
            pd.DataFrame([{"scenario": sid, "group": "flagged" if sid in todo else "control", "rung": rung,
                           "area": a, **table[a], "unbalanced": int(eng.last_unbalanced),
                           "secs": round(secs, 2)} for a in sorted(table)]
                         ).to_csv(path, mode="a", header=not os.path.exists(path), index=False)
            if secs > hl.MAX_SCENARIO_S:
                sys.exit(f"STOP: scenario {sid} took {secs:.0f} s")
        print(f"[{rung}] done in {time.time()-t0:.0f} s", flush=True)
        del eng, sh, scs
    return out


def final_rows(m):
    """First rung without a solver warning for each flagged scenario."""
    ok = m[(m["group"] == "flagged") & (m["unbalanced"] == 0)]
    return ok[ok["rung"] == ok.groupby("scenario")["rung"].transform("min")]


def judge(out):
    new = pd.read_csv(os.path.join(out, "rows.csv"), float_precision="round_trip")
    old = old_shares()[["scenario", "area"] + COLS].rename(columns={c: "old_" + c for c in COLS})
    m = new.merge(old, on=["scenario", "area"], how="left", validate="many_to_one")
    m["y"], m["y0"] = (m["share90"] >= 0.05).astype(int), (m["old_share90"] >= 0.05).astype(int)
    res = {"controls": {}}
    for rung, g in m[m["group"] == "control"].groupby("rung"):
        pos = g[g["y0"] == 1]
        c = {"scenarios": int(g["scenario"].nunique()), "pairs": len(g), "agree": int((g["y"] == g["y0"]).sum()),
             "positives": len(pos), "positives_kept": int(pos["y"].sum()),
             "flagged_now": int(g.groupby("scenario")["unbalanced"].max().sum())}
        c["pass"] = c["agree"] >= 0.98 * c["pairs"] and c["positives_kept"] == c["positives"]
        res["controls"][rung] = c
    f = final_rows(m)
    n = m[m["group"] == "flagged"]["scenario"].nunique()
    pos, both = f[f["y0"] == 1], f[(f["y0"] == 1) & (f["y"] == 1)]
    p = float(pos["y"].mean()) if len(pos) else None
    rungs = f.groupby("rung")["scenario"].nunique().to_dict()
    res["flagged"] = {
        "scenarios": int(n), "balanced": int(f["scenario"].nunique()), "by_rung": rungs,
        "old_positive_pairs": len(pos), "kept": len(both), "persistence": None if p is None else round(p, 4),
        "new_positives": int(((f["y0"] == 0) & (f["y"] == 1)).sum()),
        "median_change_in_time_to_harm_min":
            float((both["tth_ref_min"] - both["old_tth_ref_min"]).median()) if len(both) else None,
        "verdict": None if p is None else "harm is real" if p >= 0.8 else
                   "mostly numerical artefact" if p <= 0.2 else "mixed"}
    res["use_new_labels"] = bool(all(res["controls"][r]["pass"] for r in rungs)
                                 and res["flagged"]["balanced"] >= n / 2)
    json.dump(res, open(os.path.join(out, "stage_a.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))


def apply():
    res = json.load(open(os.path.join(OUT, "stage_a.json")))
    if not res["use_new_labels"]:
        sys.exit("criteria not met: stored labels stay")
    f = final_rows(pd.read_csv(os.path.join(OUT, "rows.csv"), float_precision="round_trip"))
    s = old_shares().set_index(["scenario", "area"])
    f = f.set_index(["scenario", "area"])
    s.loc[f.index, COLS + ["unbalanced", "secs"]] = f[COLS + ["unbalanced", "secs"]]
    s.loc[f.index, "setting"] = f["rung"]
    s = s.reset_index()
    s["unbalanced"] = s["unbalanced"].astype(int)
    s.to_csv(os.path.join(OUT, "shares.csv"), index=False)
    X = pd.read_csv(os.path.join(hl.ROOT, "results", "ctown", "features.csv"), float_precision="round_trip")
    n = len(X)
    m = X[["scenario", "area"]].merge(s, on=["scenario", "area"], how="left", validate="one_to_one")
    assert len(m) == n == len(s) and m["share90"].notna().all()
    y = (m["share90"] >= 0.05).astype(int)
    print(f"labels changed: {int((y != X['affected']).sum())}, harmed {int(X['affected'].sum())} -> {int(y.sum())}, "
          f"still flagged: {s.loc[s['unbalanced'] == 1, 'scenario'].nunique()}")
    X["affected"], X["tth_min"] = y, m["tth_ref_min"]
    X["unbalanced"] = m["unbalanced"]
    X.drop(columns=["loss_eur"]).to_csv(os.path.join(OUT, "features.csv"), index=False)  # old loss is not valid here


def evaluate():
    """The evaluation of the harm-definition study, unchanged, reading and writing in results/ctown_resolved."""
    ev.STORED["ctown"] = "ctown_resolved"
    ev.res_dir = lambda case: OUT
    ev.published = lambda case, ver: None
    ev.run("ctown")
    cells = json.load(open(os.path.join(OUT, "eval.json"), encoding="utf-8"))
    for c in "AB":
        vs = [ev.verdict([cells[f"{q}/{s}|{v}"] for q, s in ev.CELLS if (q, s) != ev.REF], c) for v in ev.VERSIONS]
        print(f"verdict {c}: {ev.weaker(vs)} {vs}")


if __name__ == "__main__":
    if "--apply" in sys.argv:
        apply()
    elif "--evaluate" in sys.argv:
        evaluate()
    else:
        judge(solve("--smoke" in sys.argv))
