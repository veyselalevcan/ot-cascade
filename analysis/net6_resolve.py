"""Re-solve the unbalanced Net6 scenarios with a stricter solver ladder.

  python analysis/net6_resolve.py --smoke     -> results/net6_resolved_smoke (5 unbalanced + 5 controls)
  python analysis/net6_resolve.py             -> results/net6_resolved       (96 unbalanced + 50 controls)

Rungs: strict = TRIALS 1000, DAMPLIMIT 0.1, CHECKFREQ 2, MAXCHECK 20; strict_15min = strict + 15-min hydraulic step.
Unbalanced scenarios use the first rung with no unbalanced warning; controls are solved on both rungs.
Rows are appended per scenario to rows.csv, so a stopped run keeps its work and resumes where it left off.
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
from otc.engine import ConsequenceEngine  # noqa: E402
from otc.scenario_gen import generate  # noqa: E402

HORIZON_H = 48
CASE = "net6"
FIRST_RUN = os.path.join(ROOT, "results", "net6_first_run")
MAX_SCENARIO_S = 180          # stop condition fixed before the run
RUNGS = ("strict", "strict_15min")


def apply_rung(wn, rung):
    h = wn.options.hydraulic
    h.trials, h.damplimit, h.checkfreq, h.maxcheck = 1000, 0.1, 2, 20
    if rung == "strict_15min":
        wn.options.time.hydraulic_timestep = 900
        wn.options.time.report_timestep = 3600
    return wn


def build_engine(rung):
    wn, plcs, areas, cfg = load_case(CASE)
    apply_rung(wn, rung)
    eng = ConsequenceEngine(wn, plcs, horizon_h=HORIZON_H, areas=areas)
    return eng, plcs, cfg, bool(getattr(eng, "last_unbalanced", False))


def pick_scenarios(smoke):
    meta = json.load(open(os.path.join(FIRST_RUN, "scenarios.json"), encoding="utf-8"))
    rng = random.Random(0)
    unb = sorted(m["id"] for m in meta if m["unbalanced"])
    bal_pos = sorted(m["id"] for m in meta if not m["unbalanced"] and m["affected_areas"])
    bal_neg = sorted(m["id"] for m in meta if not m["unbalanced"] and not m["affected_areas"])
    if smoke:
        return rng.sample(unb, 5), rng.sample(bal_pos, 2) + rng.sample(bal_neg, 3)
    return unb, rng.sample(bal_pos, 10) + rng.sample(bal_neg, 40)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    out = os.path.join(ROOT, "results", "net6_resolved_smoke" if args.smoke else "net6_resolved")
    os.makedirs(out, exist_ok=True)
    rows_path = os.path.join(out, "rows.csv")
    done = set()
    if os.path.exists(rows_path):
        prev = pd.read_csv(rows_path)
        done = set(zip(prev["scenario"], prev["rung"]))

    unb, ctrl = pick_scenarios(args.smoke)
    json.dump({"unbalanced": unb, "controls": ctrl}, open(os.path.join(out, "selection.json"), "w"), indent=1)
    remaining_unb = list(unb)
    log = []
    t_all = time.time()
    for rung in RUNGS:
        t0 = time.time()
        eng, plcs, cfg, base_unb = build_engine(rung)
        print(f"[{rung}] baseline {time.time()-t0:.0f} s, baseline unbalanced={base_unb}", flush=True)
        acts = [a for p in plcs for a in p.get("actuators", [])]
        scs = {s.id: s for s in generate(acts, eng.plc_of, eng.nominal, pair_sample=cfg["pair_sample"],
                                         plc_pair_sample=cfg["plc_pair_sample"])}
        missing = [i for i in unb + ctrl if i not in scs]
        assert not missing, f"scenario ids not regenerated: {missing[:3]}"
        todo = [(i, "unbalanced") for i in remaining_unb] + [(i, "control") for i in ctrl]
        still = []
        for sid, group in todo:
            if (sid, rung) in done:
                prev_unb = prev[(prev["scenario"] == sid) & (prev["rung"] == rung)]["unbalanced"].max()
                if group == "unbalanced" and prev_unb:
                    still.append(sid)
                continue
            sc = scs[sid]
            t1 = time.time()
            try:
                r = eng.assess(sc, detect_s=sc.start_s, actions=[])["no_action"]
                err = ""
            except Exception as e:   # EPANET gives no output when the hydraulics do not solve
                r, err = None, f"{type(e).__name__}: {e}"[:200]
            secs = time.time() - t1
            flag = bool(getattr(eng, "last_unbalanced", False)) if r else True
            rows = []
            for a in sorted(eng.areas):
                rows.append({"scenario": sid, "group": group, "rung": rung, "area": a,
                             "affected": int(r["time_to_hazard_min"][a] is not None) if r else None,
                             "tth_min": r["time_to_hazard_min"][a] if r else None,
                             "unbalanced": int(flag), "error": err, "secs": round(secs, 1)})
            pd.DataFrame(rows).to_csv(rows_path, mode="a", header=not os.path.exists(rows_path), index=False)
            print(f"  [{rung}] {group:10s} {sid}: {secs:.0f} s, unbalanced={flag} {err}", flush=True)
            log.append({"rung": rung, "scenario": sid, "group": group, "secs": round(secs, 1)})
            if group == "unbalanced" and flag:
                still.append(sid)
            if secs > MAX_SCENARIO_S:
                sys.exit(f"STOP: scenario {sid} took {secs:.0f} s (> {MAX_SCENARIO_S} s)")
        remaining_unb = still
        del eng
    json.dump(log, open(os.path.join(out, "timing.json"), "w"), indent=1)
    print(f"done in {time.time()-t_all:.0f} s; unbalanced after both rungs: {len(remaining_unb)}/{len(unb)}")


if __name__ == "__main__":
    main()
