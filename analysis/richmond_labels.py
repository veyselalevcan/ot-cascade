"""Third network, Richmond.

  python analysis/richmond_labels.py --gate      structural gate only, no simulation
  python analysis/richmond_labels.py --smoke     baseline check + 10 scenarios -> results/richmond_labels_smoke
  python analysis/richmond_labels.py             baseline check + all scenarios -> results/richmond_labels

Solver ladder: strict = TRIALS 1000, DAMPLIMIT 0.1, CHECKFREQ 2, MAXCHECK 20; strict_15min = strict + 15-min hydraulic step.
A scenario takes its label from the first rung that balances; if none does, it keeps strict_15min and is flagged.
Rows are appended per scenario and rung to rows.csv, so a stopped run resumes where it left off.
The final files have the layout evaluate_feature_sets.py reads.
"""
import argparse
import json
import os
import random
import sys
import time
import warnings

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
warnings.filterwarnings("ignore")

import pandas as pd  # noqa: E402

from otc.cases import load_case  # noqa: E402
from otc.coupling import coupling_stats  # noqa: E402
from otc.engine import ConsequenceEngine  # noqa: E402
from otc.logic import parse_threshold_logic  # noqa: E402
from otc.scenario_gen import generate  # noqa: E402

CASE = "richmond"
HORIZON_H = 48
MAX_SCENARIO_S = 180
RUNGS = ("strict", "strict_15min")
SMOKE_N = 10


def gate():
    """The four structural conditions fixed before the run. Reads the network file only."""
    wn, plcs, areas, _ = load_case(CASE)
    logic = parse_threshold_logic(wn)
    pumps = [a for p in plcs for a in p["actuators"] if wn.get_link(a).link_type == "Pump"]
    demand_js = [j for js in areas.values() for j in js]
    xy = {tuple(wn.get_node(j).coordinates) for j in demand_js}
    # every control must be represented in the parsed rules, one open and one close level per link
    parsed = sum(v is not None for r in logic.values()
                 for v in (r.open_below, r.close_above, r.open_above, r.close_below))
    res = {
        "1_plc_folds": (len(plcs), len(plcs) >= 4),
        "2_head_curves": ([wn.get_link(p).pump_type for p in pumps],
                          bool(pumps) and all(wn.get_link(p).pump_type == "HEAD" for p in pumps)),
        "3_controls_parsed": (f"{parsed}/{len(wn.control_name_list)}", parsed == len(wn.control_name_list)),
        "4_demand_junctions": (f"{len(demand_js)}, {len(xy)} distinct locations", len(xy) >= 40),
    }
    for k, (v, ok) in res.items():
        print(f"{'PASS' if ok else 'FAIL'}  {k}: {v}")
    for p in plcs:
        print(f"  {p['name']}: tank {p['sensors'][0]} -> {', '.join(p['actuators'])}")
    print("  controlled links that are not targets:", sorted(set(logic) - {a for p in plcs for a in p["actuators"]}))
    print("  area sizes:", {a: len(js) for a, js in areas.items()})
    return all(ok for _, ok in res.values())


def build_engine(rung):
    wn, plcs, areas, cfg = load_case(CASE)
    h = wn.options.hydraulic
    h.trials, h.damplimit, h.checkfreq, h.maxcheck = 1000, 0.1, 2, 20
    wn.options.time.report_timestep = 3600
    if rung == "strict_15min":
        wn.options.time.hydraulic_timestep = 900
    eng = ConsequenceEngine(wn, plcs, horizon_h=HORIZON_H, areas=areas)
    return eng, plcs, cfg, bool(eng.last_unbalanced)


def baseline_served(eng):
    """Lowest share, over report steps, of demand junctions getting >= 90% of expected demand."""
    under = eng._base_state[1]
    return float(1 - under.mean(axis=1).max()), int(under.any().sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if not gate():
        sys.exit("STOP: structural gate failed")
    if args.gate:
        return
    out = os.path.join(ROOT, "results", "richmond_labels_smoke" if args.smoke else "richmond_labels")
    os.makedirs(out, exist_ok=True)
    rows_path = os.path.join(out, "rows.csv")

    t_all = time.time()
    engines, usable = {}, []
    for rung in RUNGS:
        t0 = time.time()
        eng, plcs, cfg, unb = build_engine(rung)
        served, n_under = baseline_served(eng)
        lv = eng.baseline["level"]
        print(f"[{rung}] baseline {time.time()-t0:.1f} s, unbalanced={unb}, lowest served share={served:.3f}, "
              f"junctions ever under-served={n_under}", flush=True)
        print("     tank level min/max:", {t: (round(float(lv[t].min()), 2), round(float(lv[t].max()), 2)) for t in lv})
        engines[rung] = eng
        if not unb and served >= 0.9:
            usable.append(rung)
    if not usable:
        sys.exit("STOP: baseline check failed on both rungs")
    ref = engines[usable[0]]      # feature inputs come from the first rung whose baseline passes

    acts = [a for p in plcs for a in p["actuators"]]
    scs = generate(acts, ref.plc_of, ref.nominal, pair_sample=cfg["pair_sample"],
                   plc_pair_sample=cfg["plc_pair_sample"])
    print(f"{len(scs)} scenarios in the full design; usable rungs {usable}")
    if args.smoke:
        scs = random.Random(0).sample(scs, SMOKE_N)

    prev = pd.read_csv(rows_path) if os.path.exists(rows_path) else None
    done = {} if prev is None else prev.groupby(["scenario", "rung"])["unbalanced"].max().to_dict()
    todo = scs
    for rung in usable:
        eng, still = engines[rung], []
        for sc in todo:
            if (sc.id, rung) not in done:
                t1 = time.time()
                try:
                    r, err = eng.assess(sc, detect_s=sc.start_s, actions=[])["no_action"], ""
                    flag = int(eng.last_unbalanced)
                except Exception as e:   # EPANET gives no output when the hydraulics do not solve
                    r, err, flag = None, f"{type(e).__name__}: {e}"[:200], 1
                secs = time.time() - t1
                rows = [{"scenario": sc.id, "rung": rung, "area": a,
                         "affected": int(r["time_to_hazard_min"][a] is not None) if r else None,
                         "tth_min": r["time_to_hazard_min"][a] if r else None,
                         "unmet_m3": r["unmet_m3"][a] if r else None,
                         "customer_h": r["customer_hours"][a] if r else None,
                         "loss_eur": r["loss_eur"] if r else None,
                         "unbalanced": flag, "error": err, "secs": round(secs, 1)} for a in sorted(eng.areas)]
                pd.DataFrame(rows).to_csv(rows_path, mode="a", header=not os.path.exists(rows_path), index=False)
                done[(sc.id, rung)] = flag
                print(f"  [{rung}] {sc.id}: {secs:.1f} s, unbalanced={flag} {err}", flush=True)
                if secs > MAX_SCENARIO_S:
                    sys.exit(f"STOP: scenario {sc.id} took {secs:.0f} s (> {MAX_SCENARIO_S} s)")
            if done[(sc.id, rung)]:
                still.append(sc)
        todo = still

    # final labels: first balanced rung, else the last rung that gave a result (flagged)
    raw = pd.read_csv(rows_path)
    raw = raw[raw["error"].isna()]
    raw["order"] = raw["unbalanced"] * 10 + raw["rung"].map({"strict": 1, "strict_15min": 0}).where(
        raw["unbalanced"] == 1, raw["rung"].map({"strict": 0, "strict_15min": 1}))
    best = raw.groupby("scenario")["order"].transform("min")
    lab = raw[raw["order"] == best].drop(columns=["order", "error", "secs"])
    lab["affected"] = lab["affected"].astype(int)
    lab.to_csv(os.path.join(out, "labels.csv"), index=False)
    loss = lab.groupby("scenario")["loss_eur"].first()
    flg = lab.groupby("scenario")["unbalanced"].max()
    meta = [{"id": s.id, **s.meta, "loss_eur": float(loss[s.id]), "unbalanced": bool(flg[s.id])}
            for s in scs if s.id in loss.index]
    failed = [s.id for s in scs if s.id not in loss.index]
    for name, obj in (("scenarios.json", meta), ("failed.json", failed),
                      ("network.json", {"case": CASE, "closed_frac": 0.0, "removed_pipes": [],
                                        "reference_rung": usable[0], **coupling_stats(ref.base_wn, ref.areas)})):
        with open(os.path.join(out, name), "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=1)
    ref.baseline["flow"].to_pickle(os.path.join(out, "baseline_flow.pkl"))
    ref.baseline["level"].to_pickle(os.path.join(out, "baseline_level.pkl"))
    ref._expected.to_pickle(os.path.join(out, "expected_demand.pkl"))
    print(f"done in {time.time()-t_all:.0f} s; scenarios {len(meta)}, unsolvable {len(failed)}, "
          f"flagged {int(flg.sum())}, positive pairs {int(lab['affected'].sum())}/{len(lab)}")


if __name__ == "__main__":
    main()
