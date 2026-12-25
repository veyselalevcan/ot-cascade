"""Controller logic as data, and its compilation into time-gated WNTR rules.

The network file ships threshold controls of the form
    IF TANK T LEVEL BELOW a THEN <actuator> OPEN
    IF TANK T LEVEL ABOVE b THEN <actuator> CLOSED
We parse them into ThresholdRule objects. A *timeline* is a list of segments; in each
segment every controlled actuator follows either a ThresholdRule or a forced status.
Changing the logic at a given time (a parameter change, a rollback, a manual override)
is expressed as a new segment, so one deterministic simulation covers the whole story.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Union

from wntr.network.controls import (AndCondition, ControlAction, Rule,
                                   SimTimeCondition, ValueCondition)

OPEN, CLOSED = 1, 0


@dataclass(frozen=True)
class ThresholdRule:
    actuator: str
    tank: str
    open_below: Optional[float]
    close_above: Optional[float]
    # inverted rules (e.g. a bypass that opens when the tank is high); none in C-Town
    open_above: Optional[float] = None
    close_below: Optional[float] = None


@dataclass(frozen=True)
class Forced:
    actuator: str
    status: int  # OPEN / CLOSED


Logic = Dict[str, Union[ThresholdRule, Forced]]


@dataclass
class Segment:
    start_s: float
    end_s: float
    logic: Logic


_CTRL = re.compile(r"IF TANK (\S+) LEVEL (BELOW|ABOVE) ([\d.]+) THEN \S+ (\S+) STATUS IS (OPEN|CLOSED)")


def parse_threshold_logic(wn) -> Logic:
    """Read the network's tank-level threshold controls into one rule per actuator."""
    acc: Dict[str, dict] = {}
    for name in wn.control_name_list:
        m = _CTRL.search(str(wn.get_control(name)))
        if not m:
            continue
        tank, rel, val, act, status = m.groups()
        d = acc.setdefault(act, {"tank": tank, "open_below": None, "close_above": None,
                                 "open_above": None, "close_below": None})
        key = {("BELOW", "OPEN"): "open_below", ("ABOVE", "CLOSED"): "close_above",
               ("ABOVE", "OPEN"): "open_above", ("BELOW", "CLOSED"): "close_below"}[(rel, status)]
        d[key] = float(val)
    return {a: ThresholdRule(a, d["tank"], d["open_below"], d["close_above"],
                             d["open_above"], d["close_below"]) for a, d in acc.items()}


def with_changes(logic: Logic, changes: Dict[str, Union[ThresholdRule, Forced, dict]]) -> Logic:
    """Return a copy of `logic` with some actuators changed (dict = partial ThresholdRule update)."""
    out = dict(logic)
    for act, ch in changes.items():
        if isinstance(ch, dict):
            base = out[act]
            assert isinstance(base, ThresholdRule), f"{act} is not threshold-controlled"
            out[act] = replace(base, **ch)
        else:
            out[act] = ch
    return out


def _window(wn, seg: Segment):
    c = SimTimeCondition(wn, ">=", seg.start_s)
    if seg.end_s < float("inf"):
        c = AndCondition(c, SimTimeCondition(wn, "<", seg.end_s))
    return c


def compile_timeline(wn, timeline: List[Segment]) -> None:
    """Replace all controls of `wn` by time-gated rules for the given timeline."""
    for name in list(wn.control_name_list):
        wn.remove_control(name)
    k = 0
    for seg in timeline:
        win = _window(wn, seg)
        for act, rule in seg.logic.items():
            link = wn.get_link(act)
            if isinstance(rule, Forced):
                wn.add_control(f"r{k}", Rule(win, [ControlAction(link, "status", rule.status)],
                                             priority=5, name=f"r{k}"))
                k += 1
                continue
            tank = wn.get_node(rule.tank)
            if rule.open_below is not None:
                cond = AndCondition(win, ValueCondition(tank, "level", "<", rule.open_below))
                wn.add_control(f"r{k}", Rule(cond, [ControlAction(link, "status", OPEN)],
                                             priority=3, name=f"r{k}"))
                k += 1
            if rule.close_above is not None:
                cond = AndCondition(win, ValueCondition(tank, "level", ">", rule.close_above))
                wn.add_control(f"r{k}", Rule(cond, [ControlAction(link, "status", CLOSED)],
                                             priority=3, name=f"r{k}"))
                k += 1
            if rule.open_above is not None:
                cond = AndCondition(win, ValueCondition(tank, "level", ">", rule.open_above))
                wn.add_control(f"r{k}", Rule(cond, [ControlAction(link, "status", OPEN)],
                                             priority=3, name=f"r{k}"))
                k += 1
            if rule.close_below is not None:
                cond = AndCondition(win, ValueCondition(tank, "level", "<", rule.close_below))
                wn.add_control(f"r{k}", Rule(cond, [ControlAction(link, "status", CLOSED)],
                                             priority=3, name=f"r{k}"))
                k += 1
