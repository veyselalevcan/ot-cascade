"""Systematic generation of Remote Parameter Manipulation scenarios.

Effect classes per actuator (abstract, no access details):
  forced_closed   actuator put in manual-off
  forced_open     actuator put in manual-on
  shift_f         start/stop level parameters multiplied by f (f < 1 lowers them)
Group changes apply one effect to every actuator of a PLC, or of two PLCs together.
Every change is repeated at several start hours (demand phase differs).
"""
from __future__ import annotations

import random
from itertools import combinations
from typing import Dict, List

from .logic import CLOSED, OPEN, Forced, ThresholdRule
from .scenarios import H, Scenario

SHIFT_FACTORS = (0.1, 0.3, 0.6)
START_HOURS = (2, 14)   # first run with 4 start hours showed labels do not depend on start hour


def _effect(act: str, kind: str, nominal: Dict[str, ThresholdRule]):
    if kind == "forced_closed":
        return Forced(act, CLOSED)
    if kind == "forced_open":
        return Forced(act, OPEN)
    f = float(kind.split("_")[1])
    r = nominal[act]
    return {"open_below": None if r.open_below is None else r.open_below * f,
            "close_above": None if r.close_above is None else r.close_above * f}


def generate(actuators: List[str], plc_of: Dict[str, str], nominal: Dict[str, ThresholdRule],
             start_hours=START_HOURS, pair_sample=None, plc_pair_sample=None,
             seed=0) -> List[Scenario]:
    """pair_sample / plc_pair_sample: if set, keep a seeded random subset of the pairs
    (large networks); None keeps all pairs (C-Town)."""
    rng = random.Random(seed)

    def subset(items, n):
        items = list(items)
        return items if n is None or n >= len(items) else sorted(rng.sample(items, n))

    changes = []   # (change_id, plc_group, effect kind, [actuators])
    for a in actuators:
        kinds = ["forced_closed", "forced_open"]
        if a in nominal:
            kinds += [f"shift_{f}" for f in SHIFT_FACTORS]
        for k in kinds:
            changes.append((f"{a}|{k}", plc_of[a], k, [a]))
    plcs = sorted({plc_of[a] for a in actuators})
    for p in plcs:
        acts = [a for a in actuators if plc_of[a] == p]
        if len(acts) > 1:
            for k in ("forced_closed", "shift_0.3"):
                changes.append((f"{p}|{k}", p, k, acts))
    # every pair of actuators forced off: tests redundancy (parallel pumps) vs. compounding
    for a, b in subset(combinations(actuators, 2), pair_sample):
        grp = plc_of[a] if plc_of[a] == plc_of[b] else "+".join(sorted({plc_of[a], plc_of[b]}))
        changes.append((f"{a}+{b}|forced_closed", grp, "forced_closed", [a, b]))
    for p, q in subset(combinations(plcs, 2), plc_pair_sample):
        acts = [a for a in actuators if plc_of[a] in (p, q)]
        changes.append((f"{p}+{q}|forced_closed", f"{p}+{q}", "forced_closed", acts))

    out = []
    for cid, grp, kind, acts in changes:
        for h in start_hours:
            ch = {}
            for a in acts:
                k = kind if (kind.startswith("forced") or a in nominal) else "forced_closed"
                ch[a] = _effect(a, k, nominal)
            sc = Scenario(id=f"{cid}@{h}h", title=cid, description=kind, start_s=h * H, changes=ch)
            sc.meta = {"change_id": cid, "plc_group": grp, "kind": kind, "actuators": acts,
                       "start_h": h}
            out.append(sc)
    return out
