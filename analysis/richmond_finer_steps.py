"""Solve the flagged Richmond scenarios again with finer hydraulic steps.

  python analysis/richmond_finer_steps.py --smoke     2 flagged and 2 control scenarios on both steps -> results/richmond_finer_steps_smoke
  python analysis/richmond_finer_steps.py             full run and criteria                           -> results/richmond_finer_steps
  python analysis/richmond_finer_steps.py --judge     criteria only, from the stored rows

fine_5min = 5 min, finer_1min = 1 min hydraulic step; solver limits as in the stored 15 min runs, report step 1 h.
Rows are appended per scenario, so a stopped run resumes. Stored results are only read.
"""
import gc
import json
import os
import random
import shutil
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd  # noqa: E402

import richmond_labels as rich  # noqa: E402
import harm_definition_labels as hl  # noqa: E402

OUT = os.path.join(hl.ROOT, "results", "richmond_finer_steps")
OLD = os.path.join(hl.ROOT, "results", "harm_definitions_richmond", "shares.csv")
STEPS = {"fine_5min": 300, "finer_1min": 60}             # hydraulic step, s
LIMIT_S = {"fine_5min": 300, "finer_1min": 1200}         # time limit per scenario, s
COLS = ["share80", "share90", "share95", "tth_ref_min"]
CUT = hl.REF_SHARE


def old_shares():
    return pd.read_csv(OLD, float_precision="round_trip")


def groups():
    """Flagged scenarios, all controls (fine_5min) and the fixed sample of 32 controls (finer_1min)."""
    g = old_shares().groupby("scenario")
    flag, harmed = g["unbalanced"].max(), g["share90"].max() >= CUT
    flagged, control = sorted(flag[flag == 1].index), sorted(flag[flag == 0].index)
    assert (len(flagged), len(control)) == (8, 128)
    rng = random.Random(0)
    some = rng.sample([s for s in control if harmed[s]], 16)
    none = rng.sample([s for s in control if not harmed[s]], 16)
    return flagged, control, some, none


def build(step):
    wn, plcs, areas, cfg = hl.load_case("richmond")
    h = wn.options.hydraulic
    h.trials, h.damplimit, h.checkfreq, h.maxcheck = 1000, 0.1, 2, 20
    wn.options.time.report_timestep = 3600
    wn.options.time.hydraulic_timestep = STEPS[step]
    eng = hl.ConsequenceEngine(wn, plcs, horizon_h=hl.HORIZON_H, areas=areas)
    base_flag = bool(eng.last_unbalanced)
    acts = [a for p in plcs for a in p.get("actuators", [])]
    scs = hl.generate(acts, eng.plc_of, eng.nominal, pair_sample=cfg["pair_sample"],
                      plc_pair_sample=cfg["plc_pair_sample"])
    return eng, {s.id: s for s in scs}, base_flag


def solve(smoke):
    out = OUT + ("_smoke" if smoke else "")
    os.makedirs(out, exist_ok=True)
    path, base_path = os.path.join(out, "rows.csv"), os.path.join(out, "attack_free.json")
    flagged, control, some, none = groups()
    base = json.load(open(base_path)) if os.path.exists(base_path) else {}
    for step in STEPS:
        prev = pd.read_csv(path) if os.path.exists(path) else None
        done = set() if prev is None else set(prev[prev["step"] == step]["scenario"])
        todo, ctrl = flagged, control if step == "fine_5min" else some + none
        if smoke:
            todo, ctrl = flagged[:2], [some[0], none[0]]
        elif step == "finer_1min":
            fine_rows = prev[(prev["step"] == "fine_5min") & (prev["group"] == "flagged")]
            todo = sorted(fine_rows[(fine_rows["unbalanced"] == 1) | (fine_rows["over_limit"] == 1)]["scenario"].unique())
            if not todo:
                print("[finer_1min] not needed: every flagged scenario balanced on fine_5min", flush=True)
                break
        if set(todo + ctrl) <= done:
            continue
        t0 = time.time()
        eng, scs, base_flag = build(step)
        served = rich.baseline_served(eng)[0]
        base[step] = {"flagged": base_flag, "min_served": round(served, 4), "pass": not base_flag and served >= 0.9}
        json.dump(base, open(base_path, "w"), indent=1)
        sh = hl.Shares(eng)
        print(f"[{step}] setup {time.time()-t0:.1f} s, attack-free run {base[step]}, "
              f"{len(todo)} flagged + {len(ctrl)} control", flush=True)
        for sid in todo + ctrl:
            if sid in done:
                continue
            if shutil.disk_usage(hl.ROOT).free < hl.MIN_DISK_GB * 1e9:
                sys.exit("STOP: less than 1 GB free on the project drive")
            t1 = time.time()
            _, table = sh.run(scs[sid])
            secs = time.time() - t1
            pd.DataFrame([{"scenario": sid, "group": "flagged" if sid in todo else "control", "step": step,
                           "area": a, **{c: table[a][c] for c in COLS}, "unbalanced": int(eng.last_unbalanced),
                           "over_limit": int(secs > LIMIT_S[step]), "secs": round(secs, 2)} for a in sorted(table)]
                         ).to_csv(path, mode="a", header=not os.path.exists(path), index=False)
            if smoke or sid in todo:
                print(f"  {sid}: {secs:.1f} s, flagged={bool(eng.last_unbalanced)}", flush=True)
        print(f"[{step}] done in {time.time()-t0:.0f} s", flush=True)
        del eng, sh, scs
        gc.collect()
    return out


def judge(out):
    new = pd.read_csv(os.path.join(out, "rows.csv"), float_precision="round_trip")
    base = json.load(open(os.path.join(out, "attack_free.json")))
    old = old_shares()[["scenario", "area"] + COLS].rename(columns={c: "old_" + c for c in COLS})
    m = new.merge(old, on=["scenario", "area"], how="left", validate="many_to_one")
    assert m["old_share90"].notna().all() and not m.duplicated(["scenario", "area", "step"]).any()
    m["y"], m["y0"] = (m["share90"] >= CUT).astype(int), (m["old_share90"] >= CUT).astype(int)
    res = {"attack_free": base, "controls": {}}
    for step, g in m[m["group"] == "control"].groupby("step"):
        same = (g["y"] == g["y0"]) & (g["over_limit"] == 0)
        pos = g["y0"] == 1
        c = {"scenarios": int(g["scenario"].nunique()), "pairs": len(g), "agree": int(same.sum()),
             "positives": int(pos.sum()), "positives_kept": int((same & pos).sum()),
             "flagged_now": int(g.groupby("scenario")["unbalanced"].max().sum())}
        c["pass"] = c["agree"] >= 0.98 * c["pairs"] and c["positives_kept"] == c["positives"]
        res["controls"][step] = c
    good = [s for s in res["controls"] if base[s]["pass"] and res["controls"][s]["pass"]]
    fl = m[m["group"] == "flagged"]
    ok = fl[(fl["unbalanced"] == 0) & (fl["over_limit"] == 0)]
    f = ok[ok["step"].isin(good)]
    f = f[f["step"] == f.groupby("scenario")["step"].transform("min")]
    n, pos = fl["scenario"].nunique(), f[f["y0"] == 1]
    p = float(pos["y"].mean()) if len(pos) else None
    res["flagged"] = {
        "scenarios": int(n), "balanced_any_step": ok.groupby("step")["scenario"].nunique().to_dict(),
        "usable_steps": good, "balanced": int(f["scenario"].nunique()),
        "by_step": f.groupby("step")["scenario"].nunique().to_dict(),
        "old_positive_pairs": len(pos), "kept": int(pos["y"].sum()),
        "persistence": None if p is None else round(p, 4),
        "new_positives": int(((f["y0"] == 0) & (f["y"] == 1)).sum()),
        "verdict": None if p is None else "harm is real" if p >= 0.8 else
                   "mostly numerical artefact" if p <= 0.2 else "mixed"}
    res["use_new_labels"] = bool(res["flagged"]["balanced"] >= n / 2)
    f.to_csv(os.path.join(out, "final_rows.csv"), index=False)
    json.dump(res, open(os.path.join(out, "stage_a.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))
    d = m[m["y"] != m["y0"]]
    if len(d):
        print("changed labels:\n" + d[["scenario", "group", "step", "area", "old_share90", "share90", "unbalanced"]].to_string(index=False))


if __name__ == "__main__":
    smoke = "--smoke" in sys.argv
    judge(OUT + ("_smoke" if smoke else "") if "--judge" in sys.argv else solve(smoke))
