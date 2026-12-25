"""Remote Parameter Manipulation (RPM) scenarios, kept at the level of effect classes.

Each scenario says *what changes in the controller configuration and when*, not how
access was obtained. Effect classes:
  setpoint_shift  threshold parameters of an actuator's logic are changed
  forced_state    an actuator is put into a fixed manual state (mode change)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Union

from .logic import CLOSED, Forced  # noqa: F401  (OPEN not needed here)

H = 3600.0


@dataclass
class Scenario:
    id: str
    title: str
    description: str
    start_s: float
    changes: Dict[str, Union[dict, Forced]] = field(default_factory=dict)


SCENARIOS = {
    "RPM-1": Scenario(
        id="RPM-1",
        title="Pump-station set-point change (PLC1)",
        description="Start/stop level parameters of the main supply pumps are lowered, "
                    "so the pumps stop refilling tank T1.",
        start_s=6 * H,
        changes={"PU1": {"open_below": 0.2, "close_above": 0.4},
                 "PU2": {"open_below": 0.1, "close_above": 0.3}},
    ),
    "RPM-2": Scenario(
        id="RPM-2",
        title="Booster pumps forced off (PLC3)",
        description="Operating mode of the booster pumps feeding T3/T4 is switched to manual-off.",
        start_s=6 * H,
        changes={a: Forced(a, CLOSED) for a in ("PU4", "PU5", "PU6", "PU7")},
    ),
    "RPM-3": Scenario(
        id="RPM-3",
        title="Coordinated change at two pump stations (PLC1 + PLC5)",
        description="Supply pumps (PLC1) get lowered set-points and the T5/T7 pumps (PLC5) are "
                    "forced off at the same time.",
        start_s=6 * H,
        changes={"PU1": {"open_below": 0.2, "close_above": 0.4},
                 "PU2": {"open_below": 0.1, "close_above": 0.3},
                 "PU8": Forced("PU8", CLOSED), "PU10": Forced("PU10", CLOSED),
                 "PU11": Forced("PU11", CLOSED)},
    ),
}
