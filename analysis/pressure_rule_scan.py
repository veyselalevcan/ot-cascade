"""Count, on every scenario, the labels that rest on contradictory solver steps.

  python analysis/pressure_rule_scan.py ctown [n]     simulate, score with both rules (n: only the first n scenarios)
  python analysis/pressure_rule_scan.py net6 1/2      first of two independent halves, each with its own file
  python analysis/pressure_rule_scan.py summary       comparison with the labels used in the paper

Each scenario runs with the solver setting behind the label in the paper. Rows are appended per scenario in
results/pressure_rule_analyses/scan_<network>[_part].csv, so a stopped run resumes.
"""
import glob
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd  # noqa: E402

import harm_definition_labels as hl  # noqa: E402
import ctown_resolve as full_runs  # noqa: E402
from pressure_rule import Consistent  # noqa: E402

OUT = os.path.join(hl.ROOT, "results", "pressure_rule_analyses")
LABELS = {"ctown": "ctown_resolved", "net6": "harm_definitions_net6"}
COLS = [hl.col(q) for q in hl.LEVELS]
KEY = ["scenario", "area"]


def used(case):
    """Shares behind the labels in the paper, with the solver setting of each scenario."""
    return pd.read_csv(os.path.join(hl.ROOT, "results", LABELS[case], "shares.csv"), float_precision="round_trip")


def build(case, setting):
    if case == "ctown" and setting != "file":
        return full_runs.build(setting)[:2]
    return hl.build(case, setting)


def scan(case, limit=None, part=(1, 1)):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"scan_{case}" + (f"_{part[0]}" if part[1] > 1 else "") + ".csv")
    done = set(pd.read_csv(path)["scenario"]) if os.path.exists(path) else set()
    use = used(case).drop_duplicates("scenario").set_index("scenario")["setting"]
    use = use.iloc[part[0] - 1::part[1]]
    for setting in ("strict", "strict_15min", "file"):
        todo = [i for i in use.index if use[i] == setting and i not in done][:limit]
        if not todo:
            continue
        t0 = time.time()
        eng, scs = build(case, setting)
        old, new = hl.Shares(eng), Consistent(eng)
        lifted = {q: int((old.base[q] & ~new.base[q]).values.sum()) for q in hl.LEVELS}
        print(f"[{case} {setting}] setup {time.time()-t0:.0f} s, {len(todo)} scenarios, "
              f"baseline junction-steps no longer masked {list(lifted.values())}", flush=True)
        for n, sid in enumerate(todo, 1):
            run, a = old.run(scs[sid])
            flag = int(eng.last_unbalanced)
            b = new.table(run, scs[sid].start_s)
            pd.DataFrame([{"scenario": sid, "setting": setting, "area": k, **{"old_" + c: a[k][c] for c in COLS},
                           "old_tth": a[k]["tth_ref_min"], **{c: b[k][c] for c in COLS},
                           "tth": b[k]["tth_ref_min"], "unbalanced": flag} for k in sorted(a)]
                         ).to_csv(path, mode="a", header=not os.path.exists(path), index=False)
            if n % 100 == 0:
                print(f"  {n}/{len(todo)}, {time.time()-t0:.0f} s", flush=True)
        del eng, scs, old, new
    print(f"[done] {case}", flush=True)


def summary():
    res = {}
    for case in LABELS:
        U, S = used(case), pd.concat(
            [pd.read_csv(p, float_precision="round_trip") for p in sorted(glob.glob(os.path.join(OUT, f"scan_{case}*.csv")))])
        assert not S.duplicated(KEY).any()
        m = U.merge(S, on=KEY, how="left", validate="one_to_one", suffixes=("_used", ""))
        miss = m["setting"].isna()
        off = pd.concat([(m[c + "_used"] - m["old_" + c]).abs() for c in COLS], axis=1).max(axis=1)
        d = {"pairs": len(m), "not_scanned": int(miss.sum()),
             "scenarios_not_reproduced": sorted(m[~miss & (off > 1e-9)]["scenario"].unique()),
             "pairs_with_any_share_changed": int(sum((m[c] != m["old_" + c]).astype(int) for c in COLS)[~miss].gt(0).sum()),
             "time_to_harm_changed": int((m["tth"].fillna(-1) != m["old_tth"].fillna(-1)).sum()), "definitions": {}}
        for c in COLS:
            for a in hl.AREA_SHARES:
                y0, y1 = m["old_" + c] >= a, m[c] >= a
                d["definitions"][f"{c[5:]}/{round(a*100)}"] = {
                    "harmed_old": int(y0.sum()), "lost": int((y0 & ~y1).sum()), "gained": int((~y0 & y1).sum())}
        res[case] = d
    json.dump(res, open(os.path.join(OUT, "scan_summary.json"), "w"), indent=1)
    print(json.dumps(res))


if __name__ == "__main__":
    if sys.argv[1] == "summary":
        summary()
    else:
        arg = sys.argv[2] if len(sys.argv) > 2 else ""
        if "/" in arg:
            scan(sys.argv[1], part=tuple(map(int, arg.split("/"))))
        else:
            scan(sys.argv[1], int(arg) if arg else None)
