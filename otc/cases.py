"""Network cases. Everything network-specific lives here so features, model and labels stay the same.

  ctown  C-Town (DHALSIM): 5 DMAs from demand patterns, 9 PLCs from the DHALSIM config
  net6   WNTR Net6: areas = k-means on junction coordinates (k=8, seed 0); one PLC per control
         tank, holding every pump whose threshold rule reads that tank
  richmond  Exeter benchmark: same area and PLC rules as net6, all pairs
"""
from __future__ import annotations

import os
from collections import defaultdict
from typing import Dict, List

import numpy as np
import yaml

from .logic import parse_threshold_logic
from .plant import demand_areas, load_network, load_plcs

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CASES = {
    "ctown": {"inp": "data/ctown/ctown_map.inp", "plcs": "data/ctown/ctown_plcs.yaml",
              "areas": "patterns", "pair_sample": None, "plc_pair_sample": None},
    "net6": {"inp": "data/net6/Net6.inp", "plcs": "data/net6/net6_plcs.yaml",
             "areas": ("kmeans", 8, 0), "pair_sample": 300, "plc_pair_sample": 60,
             # EPANET halted on 6.5% of scenarios; keep solving and flag them instead
             "unbalanced": ("CONTINUE", 10)},
    "richmond": {"inp": "data/richmond/Richmond_standard.inp", "plcs": "data/richmond/richmond_plcs.yaml",
                 "areas": ("kmeans", 8, 0), "pair_sample": None, "plc_pair_sample": None,
                 "unbalanced": ("CONTINUE", 10)},
}


def kmeans_areas(wn, k: int, seed: int, iters: int = 100) -> Dict[str, List[str]]:
    """Plain Lloyd k-means on coordinates of junctions with demand (no sklearn dependency here)."""
    js = [j for j in wn.junction_name_list
          if wn.get_node(j).demand_timeseries_list
          and wn.get_node(j).demand_timeseries_list[0].base_value > 0]
    xy = np.array([wn.get_node(j).coordinates for j in js], float)
    rng = np.random.default_rng(seed)
    c = xy[rng.choice(len(xy), k, replace=False)]
    for _ in range(iters):
        lab = np.argmin(((xy[:, None, :] - c[None]) ** 2).sum(-1), axis=1)
        new = np.array([xy[lab == i].mean(0) if (lab == i).any() else c[i] for i in range(k)])
        if np.allclose(new, c):
            break
        c = new
    # name areas by x then y of centroid so names are stable
    order = np.lexsort((c[:, 1], c[:, 0]))
    out = defaultdict(list)
    for j, l in zip(js, lab):
        out[f"Z{int(np.where(order == l)[0][0]) + 1}"].append(j)
    return dict(sorted(out.items()))


def tank_plcs(wn) -> List[dict]:
    """One PLC per control tank; actuators = pumps/valves whose rule reads that tank."""
    by_tank = defaultdict(list)
    for a, r in parse_threshold_logic(wn).items():
        if wn.get_link(a).link_type in ("Pump", "Valve"):
            by_tank[r.tank].append(a)
    tanks = sorted(by_tank)
    return [{"name": f"PLC{i + 1}", "sensors": [t], "actuators": sorted(by_tank[t])}
            for i, t in enumerate(tanks)]


def load_case(name: str):
    cfg = CASES[name]
    wn = load_network(os.path.join(ROOT, cfg["inp"]))
    plc_path = os.path.join(ROOT, cfg["plcs"])
    if not os.path.exists(plc_path):
        with open(plc_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(tank_plcs(wn), f, sort_keys=False)
    plcs = load_plcs(plc_path)
    if cfg["areas"] == "patterns":
        areas = demand_areas(wn)
    else:
        _, k, seed = cfg["areas"]
        areas = kmeans_areas(wn, k, seed)
    if cfg.get("unbalanced"):
        wn.options.hydraulic.unbalanced, wn.options.hydraulic.unbalanced_value = cfg["unbalanced"]
    return wn, plcs, areas, cfg
