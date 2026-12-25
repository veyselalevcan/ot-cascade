"""Run every generated scenario (no action) through the Consequence Engine.

  python analysis/generate_scenarios.py                       -> results/ctown (full network)
  python analysis/generate_scenarios.py --closed-frac 0.5     -> results/coupling/c050 (half the loop pipes removed)

Output: labels.csv (one row per scenario x area), scenarios.json, network.json, baseline pickles.
"""
import argparse
import json
import os
import sys
import time
import warnings

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
warnings.filterwarnings("ignore")

import pandas as pd  # noqa: E402

from otc.coupling import coupling_stats, loop_pipes, remove_pipes  # noqa: E402
from otc.engine import ConsequenceEngine  # noqa: E402
from otc.cases import load_case  # noqa: E402
from otc.scenario_gen import generate  # noqa: E402

HORIZON_H = 48


def network_for(closed_frac: float, case: str = "ctown"):
    """Return (wn, plcs, areas, cfg, removed pipes). Loop order comes from the full-network baseline flow."""
    wn, plcs, areas, cfg = load_case(case)
    if closed_frac <= 0:
        return wn, plcs, areas, cfg, []
    assert case == "ctown", "coupling sweep is only defined for C-Town"
    flow = pd.read_pickle(os.path.join(ROOT, "results", "ctown", "baseline_flow.pkl")).mean()
    loops = loop_pipes(wn, flow)
    removed = loops[:round(closed_frac * len(loops))]
    return remove_pipes(wn, removed), plcs, areas, cfg, removed


def out_dir_for(closed_frac: float, case: str = "ctown"):
    if case != "ctown":
        return os.path.join(ROOT, "results", f"{case}_first_run")
    if closed_frac <= 0:
        return os.path.join(ROOT, "results", "ctown")
    return os.path.join(ROOT, "results", "coupling", f"c{round(closed_frac * 100):03d}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--closed-frac", type=float, default=0.0)
    ap.add_argument("--case", default="ctown")
    args = ap.parse_args()
    out_dir = out_dir_for(args.closed_frac, args.case)
    os.makedirs(out_dir, exist_ok=True)
    wn, plcs, areas, cfg, removed = network_for(args.closed_frac, args.case)
    eng = ConsequenceEngine(wn, plcs, horizon_h=HORIZON_H, areas=areas)
    stats = coupling_stats(wn, eng.areas)
    base_under = int(eng._base_state[1].any().sum())
    with open(os.path.join(out_dir, "network.json"), "w", encoding="utf-8") as f:
        json.dump({"case": args.case, "closed_frac": args.closed_frac, "removed_pipes": removed, **stats,
                   "baseline_underserved_junctions": base_under}, f, indent=1)
    acts = [a for p in plcs for a in p.get("actuators", [])]
    scs = generate(acts, eng.plc_of, eng.nominal, pair_sample=cfg["pair_sample"],
                   plc_pair_sample=cfg["plc_pair_sample"])
    print(f"{out_dir}: {len(scs)} scenarios, horizon {HORIZON_H} h, removed {len(removed)} pipes, "
          f"{stats}, baseline under-served junctions {base_under}")
    rows, meta, failed = [], [], []
    t0 = time.time()
    for i, sc in enumerate(scs):
        try:
            r = eng.assess(sc, detect_s=sc.start_s, actions=[])["no_action"]
        except Exception as e:   # EPANET gives no output when the hydraulics do not solve
            failed.append({"id": sc.id, "error": f"{type(e).__name__}: {e}"[:200]})
            print(f"  FAILED {sc.id}: {type(e).__name__}", flush=True)
            continue
        for a in sorted(eng.areas):
            rows.append({"scenario": sc.id, **{k: v for k, v in sc.meta.items() if k != "actuators"},
                         "actuators": "+".join(sc.meta["actuators"]), "area": a,
                         "affected": int(r["time_to_hazard_min"][a] is not None),
                         "tth_min": r["time_to_hazard_min"][a],
                         "unmet_m3": r["unmet_m3"][a], "customer_h": r["customer_hours"][a],
                         "unbalanced": int(getattr(eng, "last_unbalanced", False))})
        meta.append({"id": sc.id, **sc.meta, "loss_eur": r["loss_eur"],
                     "affected_areas": r["affected_areas"],
                     "unbalanced": bool(getattr(eng, "last_unbalanced", False))})
        if (i + 1) % 50 == 0:
            print(f"  {i+1}/{len(scs)}  {time.time()-t0:.0f} s", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "labels.csv"), index=False)
    with open(os.path.join(out_dir, "scenarios.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    eng.baseline["flow"].to_pickle(os.path.join(out_dir, "baseline_flow.pkl"))
    eng.baseline["level"].to_pickle(os.path.join(out_dir, "baseline_level.pkl"))
    eng._expected.to_pickle(os.path.join(out_dir, "expected_demand.pkl"))
    with open(os.path.join(out_dir, "failed.json"), "w", encoding="utf-8") as f:
        json.dump(failed, f, indent=1)
    print(f"failed (excluded) scenarios: {len(failed)}; unbalanced (kept, flagged): "
          f"{sum(m['unbalanced'] for m in meta)}")
    pos = df.groupby("scenario")["affected"].max()
    print(f"done in {time.time()-t0:.0f} s; scenarios with any affected area: {int(pos.sum())}/{len(pos)}; "
          f"positive (scenario, area) pairs: {int(df['affected'].sum())}/{len(df)}")


if __name__ == "__main__":
    main()
