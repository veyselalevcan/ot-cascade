"""Harm labels under nine definitions of harm, one simulation per scenario.

  python analysis/harm_definition_labels.py --test                 one-network check against the engine's own labels
  python analysis/harm_definition_labels.py --case ctown --smoke   -> results/harm_definitions_ctown_smoke (10 scenarios)
  python analysis/harm_definition_labels.py --case ctown           -> results/harm_definitions_ctown       (all scenarios)

shares.csv holds, per scenario and area, the largest share of demand junctions that are under-served at the same
step for service levels of 80, 90 and 95%. An area is harmed under (level, area share) when that number reaches
the area share. Each scenario uses the solver setting behind its stored label. Rows are appended per scenario,
so a stopped run resumes where it left off. No demand series is written to disk.
"""
import argparse
import gc
import json
import os
import random
import shutil
import sys
import time
import warnings

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
warnings.filterwarnings("ignore")

import pandas as pd  # noqa: E402

from otc.cases import load_case  # noqa: E402
from otc.engine import INF, ConsequenceEngine  # noqa: E402
from otc.logic import Segment, with_changes  # noqa: E402
from otc.scenario_gen import generate  # noqa: E402

HORIZON_H = 48
LEVELS = (0.80, 0.90, 0.95)
AREA_SHARES = (0.05, 0.10, 0.20)
REF_LEVEL, REF_SHARE = 0.90, 0.05
MAX_SCENARIO_S = 180          # stop conditions fixed before the run
MIN_DISK_GB = 1.0
STORED = {"ctown": "ctown", "net6": "net6_resolved", "richmond": "richmond_labels"}


def col(level):
    return f"share{round(level * 100)}"


def stored_labels(case):
    return pd.read_csv(os.path.join(ROOT, "results", STORED[case], "labels.csv"))


def solver_settings(case):
    """Scenario id -> solver setting that produced its stored label ('file', 'strict' or 'strict_15min')."""
    ids = list(dict.fromkeys(stored_labels(case)["scenario"]))
    if case == "richmond":
        return {i: "strict_15min" for i in ids}
    use = {i: "file" for i in ids}
    if case == "net6":
        r = pd.read_csv(os.path.join(ROOT, "results", "net6_resolved", "rows.csv"))
        ok = r[(r["group"] == "unbalanced") & (r["unbalanced"] == 0)]
        use.update(ok.groupby("scenario")["rung"].min().to_dict())
    return use


def build(case, setting):
    """Engine and its scenarios for one solver setting (same options as the earlier runs)."""
    wn, plcs, areas, cfg = load_case(case)
    if setting != "file":
        h = wn.options.hydraulic
        h.trials, h.damplimit, h.checkfreq, h.maxcheck = 1000, 0.1, 2, 20
        if setting == "strict_15min":
            wn.options.time.hydraulic_timestep = 900
        if setting == "strict_15min" or case == "richmond":
            wn.options.time.report_timestep = 3600
    eng = ConsequenceEngine(wn, plcs, horizon_h=HORIZON_H, areas=areas)
    acts = [a for p in plcs for a in p.get("actuators", [])]
    scs = generate(acts, eng.plc_of, eng.nominal, pair_sample=cfg["pair_sample"],
                   plc_pair_sample=cfg["plc_pair_sample"])
    return eng, {s.id: s for s in scs}


class Shares:
    """Under-served share per area for every service level, relative to the attack-free run."""

    def __init__(self, eng):
        self.eng = eng
        self.js = [j for v in eng.areas.values() for j in v]
        self.exp = eng._expected[self.js]
        self.base = {q: self._under(eng.baseline, q) for q in LEVELS}

    def _under(self, run, level):
        return (run["demand"][self.js].clip(lower=0) < level * self.exp) & (self.exp > 1e-7)

    def run(self, sc):
        eng = self.eng
        out = eng._simulate([Segment(0, sc.start_s, eng.nominal),
                             Segment(sc.start_s, INF, with_changes(eng.nominal, sc.changes))])
        return out, self.table(out, sc.start_s)

    def table(self, out, start_s):
        rows = {a: {} for a in self.eng.areas}
        for q in LEVELS:
            under = self._under(out, q) & ~self.base[q]
            under = under[under.index >= start_s]
            for a, js in self.eng.areas.items():
                frac = under[js].mean(axis=1)
                rows[a][col(q)] = float(frac.max())
                if q == REF_LEVEL:
                    bad = frac[frac >= REF_SHARE]
                    rows[a]["tth_ref_min"] = None if bad.empty else round((bad.index[0] - start_s) / 60.0, 1)
        return rows


def pick(case, use, smoke):
    if not smoke:
        return list(use)
    rng = random.Random(0)
    if case != "net6":
        return rng.sample(sorted(use), 10)
    solved = sorted(i for i, s in use.items() if s != "file")
    return rng.sample(solved, 5) + rng.sample(sorted(set(use) - set(solved)), 5)


def compare(case, path):
    """Reproduction gate: labels at the reference definition must equal the stored ones."""
    new = pd.read_csv(path, float_precision="round_trip")
    m = new.merge(stored_labels(case)[["scenario", "area", "affected", "tth_min"]], on=["scenario", "area"],
                  how="left", validate="one_to_one")
    lab = (m[col(REF_LEVEL)] >= REF_SHARE).astype(int)
    bad = m[lab != m["affected"]]
    tth = m[m["tth_ref_min"].fillna(-1) != m["tth_min"].fillna(-1)]
    print(f"[{case}] pairs {len(m)}, stored harmed {int(m['affected'].sum())}, label mismatches {len(bad)}, "
          f"time-to-harm mismatches {len(tth)}, flagged scenarios "
          f"{int(new.groupby('scenario')['unbalanced'].max().sum())}")
    if len(bad):
        print(bad.to_string(index=False))
    print("harmed pairs per definition: " + ", ".join(
        f"{round(q*100)}/{round(s*100)}={int((new[col(q)] >= s).sum())}" for q in LEVELS for s in AREA_SHARES))
    return len(bad) == 0


def label_run(case, smoke):
    out = os.path.join(ROOT, "results", f"harm_definitions_{case}" + ("_smoke" if smoke else ""))
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, "shares.csv")
    done = set(pd.read_csv(path)["scenario"]) if os.path.exists(path) else set()
    use = solver_settings(case)
    ids = pick(case, use, smoke)
    t_all = time.time()
    for setting in ("file", "strict", "strict_15min"):
        todo = [i for i in ids if use[i] == setting and i not in done]
        if not todo:
            continue
        t0 = time.time()
        eng, scs = build(case, setting)
        missing = [i for i in todo if i not in scs]
        assert not missing, f"scenario ids not regenerated: {missing[:3]}"
        sh = Shares(eng)
        print(f"[{case} {setting}] setup {time.time()-t0:.1f} s, {len(todo)} scenarios", flush=True)
        for n, sid in enumerate(todo, 1):
            if shutil.disk_usage(ROOT).free < MIN_DISK_GB * 1e9:
                sys.exit("STOP: less than 1 GB free on the project drive")
            t1 = time.time()
            _, table = sh.run(scs[sid])
            secs = time.time() - t1
            rows = [{"scenario": sid, "setting": setting, "area": a, **table[a],
                     "unbalanced": int(eng.last_unbalanced), "secs": round(secs, 2)} for a in sorted(table)]
            pd.DataFrame(rows).to_csv(path, mode="a", header=not os.path.exists(path), index=False)
            if secs > MAX_SCENARIO_S:
                sys.exit(f"STOP: scenario {sid} took {secs:.0f} s (> {MAX_SCENARIO_S} s)")
            if smoke or n % 50 == 0:
                print(f"  {n}/{len(todo)} {sid}: {secs:.1f} s", flush=True)
        del eng, sh, scs
        gc.collect()
    print(f"done in {time.time()-t_all:.0f} s")
    s = pd.read_csv(path).drop_duplicates("scenario").groupby("setting")["secs"].agg(["count", "mean", "max"])
    json.dump(s.round(2).to_dict("index"), open(os.path.join(out, "timing.json"), "w"), indent=1)
    print(s.round(2).to_string())
    if not compare(case, path):
        sys.exit("STOP: labels differ from the stored ones")


def test():
    """Labels derived from the shares equal the engine's own labels, for all nine definitions."""
    eng, scs = build("ctown", "file")
    sh = Shares(eng)
    lab = stored_labels("ctown")
    harmed = sorted(lab[lab["affected"] == 1]["scenario"].unique())
    checked = positives = 0
    for sid in random.Random(0).sample(harmed, 3):
        sc = scs[sid]
        out, table = sh.run(sc)
        for q in LEVELS:
            for s in AREA_SHARES:
                del eng._base_state           # rebuild the engine's own baseline mask for this level
                eng.thr, eng.area_frac = q, s
                eng._base_state = eng._junction_state(eng.baseline)
                ref = eng._outcome("no_action", "", out, sc.start_s).time_to_hazard_min
                for a in eng.areas:
                    assert (table[a][col(q)] >= s) == (ref[a] is not None), (sid, q, s, a)
                    checked += 1
                    positives += ref[a] is not None
                    if (q, s) == (REF_LEVEL, REF_SHARE):
                        assert table[a]["tth_ref_min"] == ref[a], (sid, a)
    assert 0 < positives < checked, "test needs both harmed and unharmed areas"
    print(f"test passed: {checked} labels equal, {positives} harmed")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", choices=sorted(STORED))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--test", action="store_true")
    a = ap.parse_args()
    if a.test:
        test()
    elif a.case:
        label_run(a.case, a.smoke)
    else:
        ap.error("give --test or --case")
