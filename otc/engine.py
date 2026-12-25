"""Consequence & Cascade Engine.

Given a scenario (a configuration change at t0), the time it is detected, and candidate
response actions, the engine runs the hydraulic model forward for every option
(no action, each action) and reports, per demand area:
  - time to hazard  (first time service ratio < threshold after t0)
  - unmet demand volume and affected customer-minutes
  - an estimated EUR loss (parameters are explicit assumptions, see LossModel)
The simulation is deterministic, so "the state at detection time" is reproduced exactly by
re-running from t=0 with the same history and branching only after the action time.
"""
from __future__ import annotations

import copy
import os
import tempfile
import glob
import shutil
import weakref
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import wntr

from .logic import (Forced, Logic, Segment, compile_timeline,
                    parse_threshold_logic, with_changes)
from .plant import demand_areas, plc_of
from .scenarios import Scenario

INF = float("inf")


@dataclass
class LossModel:
    """Explicit, editable assumptions; not measured values."""
    eur_per_m3_unmet: float = 5.0           # value of water not delivered
    eur_per_customer_hour: float = 2.0       # service-interruption penalty
    m3s_per_customer: float = 0.2 / 86400    # 200 L/day per customer


@dataclass
class Action:
    id: str
    label: str
    changes: Dict[str, object]   # actuator -> ThresholdRule | Forced (absolute, not partial)
    plc: Optional[str] = None
    irreversible: bool = False


@dataclass
class Outcome:
    option: str
    label: str
    time_to_hazard_min: Dict[str, Optional[float]]
    unmet_m3: Dict[str, float]
    customer_hours: Dict[str, float]
    loss_eur: float
    tank_min_level: Dict[str, float]
    affected_areas: List[str]
    first_hazard_min: Optional[float]
    node_time_to_hazard_min: Dict[str, float] = field(default_factory=dict)


class ConsequenceEngine:
    def __init__(self, wn, plcs, horizon_h: float = 72.0, service_threshold: float = 0.9,
                 area_hazard_fraction: float = 0.05, loss: LossModel = LossModel(), areas=None):
        """An area is 'in hazard' once >= area_hazard_fraction of its demand junctions get
        < service_threshold of their expected demand (and were served in the baseline)."""
        self.area_frac = area_hazard_fraction
        self.materiality_eur = 5000.0
        self.materiality_frac = 0.01
        self.base_wn = wn
        self.base_wn.options.time.duration = int(horizon_h * 3600)
        self.plcs = plcs
        self.plc_of = plc_of(plcs)
        self.areas = areas if areas is not None else demand_areas(wn)
        self.thr = service_threshold
        self.loss = loss
        self.nominal: Logic = parse_threshold_logic(wn)
        # scratch on the project drive; each run's files are deleted after reading (Net6 runs are ~10 MB)
        scratch = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".scratch")
        os.makedirs(scratch, exist_ok=True)
        self._tmp = tempfile.mkdtemp(prefix="otc_", dir=scratch)
        weakref.finalize(self, shutil.rmtree, self._tmp, True)
        self._runs = 0
        self._expected = None
        self.baseline = self._simulate([Segment(0, INF, self.nominal)])
        self._base_state = self._junction_state(self.baseline)

    # ---------- simulation ----------
    def _simulate(self, timeline: List[Segment]) -> dict:
        wn = copy.deepcopy(self.base_wn)
        compile_timeline(wn, timeline)
        self._runs += 1
        prefix = os.path.join(self._tmp, f"run{self._runs}")
        try:
            res = wntr.sim.EpanetSimulator(wn).run_sim(file_prefix=prefix)
            try:   # EPANET reports when it had to continue past an unbalanced hydraulic step
                rpt = open(prefix + ".rpt", errors="ignore").read().lower()
                self.last_unbalanced = "unbalanced" in rpt or "may be unstable" in rpt
            except OSError:
                self.last_unbalanced = False
        finally:
            for f in glob.glob(prefix + ".*"):
                try:
                    os.remove(f)
                except OSError:
                    pass
        demand = res.node["demand"]
        if self._expected is None:
            # wntr ignores PATTERN START, EPANET does not: read the patterns from that offset (0 on C-Town, Net6)
            t0 = int(wn.options.time.pattern_start)
            exp = wntr.metrics.expected_demand(wn, start_time=t0, end_time=t0 + wn.options.time.duration)
            exp.index = exp.index - t0
            self._expected = exp.reindex(demand.index, method="ffill")
        return {"demand": demand, "pressure": res.node["pressure"], "flow": res.link["flowrate"],
                "level": res.node["pressure"][wn.tank_name_list]}

    def _junction_state(self, run: dict):
        """Per-junction deficit and under-service flags, *relative to the no-attack baseline*."""
        js = [j for v in self.areas.values() for j in v]
        exp = self._expected[js]
        got = run["demand"][js].clip(lower=0)
        deficit = (exp - got).clip(lower=0)
        under = (got < self.thr * exp) & (exp > 1e-7)
        if hasattr(self, "_base_state"):
            d0, u0 = self._base_state
            deficit = (deficit - d0).clip(lower=0)
            under = under & ~u0
        return deficit, under

    def _outcome(self, option: str, label: str, run: dict, t0: float) -> Outcome:
        deficit, under = self._junction_state(run)
        dt = float(run["demand"].index[1] - run["demand"].index[0])
        mask = deficit.index >= t0
        deficit, under = deficit[mask], under[mask]
        tth, unmet, chours = {}, {}, {}
        node_tth = {}
        for j in under.columns[under.any()]:
            node_tth[j] = round((under.index[under[j].values.argmax()] - t0) / 60.0, 1)
        for a, js in self.areas.items():
            frac = under[js].mean(axis=1)            # share of the area's customers under-served
            bad = frac[frac >= self.area_frac]
            tth[a] = None if bad.empty else round((bad.index[0] - t0) / 60.0, 1)
            d = deficit[js].sum(axis=1)
            unmet[a] = round(float(d.sum() * dt), 1)
            chours[a] = round(float((d / self.loss.m3s_per_customer).sum() * dt / 3600.0), 1)
        loss = sum(unmet.values()) * self.loss.eur_per_m3_unmet + \
            sum(chours.values()) * self.loss.eur_per_customer_hour
        affected = sorted([a for a, t in tth.items() if t is not None], key=lambda a: tth[a])
        first = min([t for t in tth.values() if t is not None], default=None)
        lvl = {k: round(float(v), 2) for k, v in run["level"][run["level"].index >= t0].min().items()}
        return Outcome(option, label, tth, unmet, chours, round(loss, 0), lvl, affected, first,
                       node_time_to_hazard_min=node_tth)

    # ---------- public API ----------
    def candidate_actions(self, sc: Scenario) -> List[Action]:
        touched = sorted({self.plc_of.get(a, "?") for a in sc.changes})
        acts = []
        for p in touched:
            acts_p = [a for a in sc.changes if self.plc_of.get(a) == p]
            acts.append(Action(f"rollback:{p}", f"Restore last known-good configuration on {p}",
                               {a: self.nominal[a] for a in acts_p if a in self.nominal}
                               | {a: self.nominal.get(a, Forced(a, 1)) for a in acts_p
                                  if a not in self.nominal}, plc=p))
            acts.append(Action(f"manual:{p}", f"Put {p} pumps in local manual-on",
                               {a: Forced(a, 1) for a in acts_p}, plc=p))
        if len(touched) > 1:
            allc = {a: self.nominal[a] for a in sc.changes if a in self.nominal}
            acts.append(Action("rollback:ALL", "Restore known-good configuration on all affected PLCs",
                               allc))
        return acts

    def assess(self, sc: Scenario, detect_s: float, action_delay_s: float = 600.0,
               actions: Optional[List[Action]] = None) -> dict:
        attacked = with_changes(self.nominal, sc.changes)
        t_act = detect_s + action_delay_s
        options = [("no_action", "No action",
                    [Segment(0, sc.start_s, self.nominal), Segment(sc.start_s, INF, attacked)])]
        for act in (actions if actions is not None else self.candidate_actions(sc)):
            after = dict(attacked)
            after.update(act.changes)
            options.append((act.id, act.label,
                            [Segment(0, sc.start_s, self.nominal),
                             Segment(sc.start_s, t_act, attacked),
                             Segment(t_act, INF, after)]))
        outs = [self._outcome(o, l, self._simulate(tl), sc.start_s) for o, l, tl in options]
        base = self._outcome("baseline", "No attack", self.baseline, sc.start_s)
        # Rank: options whose loss is within a materiality band of the best are treated as
        # equivalent, and then the least intrusive one wins (full rollback > partial rollback
        # > manual override). Avoids recommending manual operation for noise-level differences.
        best = min((o.loss_eur for o in outs[1:]), default=0.0)
        band = max(self.materiality_eur, self.materiality_frac * outs[0].loss_eur)

        def pref(o):
            return 0 if o.option == "rollback:ALL" else 1 if o.option.startswith("rollback") else 2
        ranked = sorted(outs[1:], key=lambda o: (o.loss_eur > best + band, len(o.affected_areas),
                                                 pref(o), o.loss_eur))
        return {
            "scenario": asdict(sc) | {"changes": {k: str(v) for k, v in sc.changes.items()}},
            "detect_min": round((detect_s - sc.start_s) / 60, 1),
            "action_at_min": round((t_act - sc.start_s) / 60, 1),
            "baseline": asdict(base),
            "no_action": asdict(outs[0]),
            "options": [asdict(o) for o in outs[1:]],
            "recommended": asdict(ranked[0]) if ranked else None,
            "avoided_loss_eur": round(outs[0].loss_eur - ranked[0].loss_eur, 0) if ranked else 0,
            "simulations": len(outs),
        }
