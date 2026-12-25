"""Multi-layer plant graph for the water-network domain pack (C-Town).

Layers (node attribute `layer`):
  cyber        remote-access gateway, SCADA
  control      PLCs
  physical     junctions, tanks, reservoir, and pumps/valves as nodes
  consequence  demand areas (DMAs) whose service is the loss we care about
Edge attribute `kind`: hydraulic, measures, commands, data, supervises, conduit, serves.
"""
from __future__ import annotations

import re
from collections import defaultdict
from typing import Dict, List

import networkx as nx
import wntr
import yaml

from .logic import parse_threshold_logic


def load_network(inp_path: str, required_pressure: float = 15.0):
    wn = wntr.network.WaterNetworkModel(inp_path)
    wn.options.hydraulic.demand_model = "PDD"
    wn.options.hydraulic.required_pressure = required_pressure
    wn.options.hydraulic.minimum_pressure = 0.0
    return wn


def demand_areas(wn) -> Dict[str, List[str]]:
    """Group junctions with demand by their demand pattern (DMA1_pat -> DMA1)."""
    areas: Dict[str, List[str]] = defaultdict(list)
    for j in wn.junction_name_list:
        ts = wn.get_node(j).demand_timeseries_list
        if not ts or ts[0].base_value <= 0:
            continue
        pat = ts[0].pattern_name or "default"
        areas[re.sub(r"_pat$", "", pat)].append(j)
    return dict(areas)


def load_plcs(path: str) -> List[dict]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_plant_graph(wn, plcs: List[dict]) -> nx.MultiDiGraph:
    g = nx.MultiDiGraph()
    # physical layer
    for n in wn.node_name_list:
        node = wn.get_node(n)
        g.add_node(n, layer="physical", type=node.node_type.lower(),
                   pos=tuple(node.coordinates) if node.coordinates else None)
    for name, link in wn.links():
        a, b = link.start_node_name, link.end_node_name
        if link.link_type in ("Pump", "Valve"):
            pa, pb = wn.get_node(a).coordinates, wn.get_node(b).coordinates
            pos = ((pa[0] + pb[0]) / 2, (pa[1] + pb[1]) / 2) if pa and pb else None
            g.add_node(name, layer="physical", type=link.link_type.lower(), pos=pos)
            g.add_edge(a, name, kind="hydraulic", link=name)
            g.add_edge(name, b, kind="hydraulic", link=name)
        else:
            g.add_edge(a, b, kind="hydraulic", link=name)
            g.add_edge(b, a, kind="hydraulic", link=name)
    # consequence layer
    for area, juncs in demand_areas(wn).items():
        g.add_node(area, layer="consequence", type="demand_area", n_junctions=len(juncs))
        for j in juncs:
            g.add_edge(j, area, kind="serves")
    # control + cyber layers
    g.add_node("SCADA", layer="cyber", type="scada")
    g.add_node("REMOTE_ACCESS", layer="cyber", type="remote_gateway")
    g.add_edge("REMOTE_ACCESS", "SCADA", kind="conduit")
    sensor_owner = {}
    for plc in plcs:
        p = plc["name"]
        g.add_node(p, layer="control", type="plc",
                   actuators=plc.get("actuators", []), sensors=plc.get("sensors", []))
        g.add_edge("SCADA", p, kind="supervises")
        for s in plc.get("sensors", []):
            if s in wn.tank_name_list:
                g.add_edge(s, p, kind="measures")
                sensor_owner[s] = p
        for a in plc.get("actuators", []):
            g.add_edge(p, a, kind="commands")
    # PLC-to-PLC data dependencies: actuator logic reads a tank owned by another PLC
    owner_of_act = {a: plc["name"] for plc in plcs for a in plc.get("actuators", [])}
    for act, rule in parse_threshold_logic(wn).items():
        src, dst = sensor_owner.get(rule.tank), owner_of_act.get(act)
        if src and dst and src != dst:
            g.add_edge(src, dst, kind="data", tank=rule.tank)
    return g


def plc_of(plcs: List[dict]) -> Dict[str, str]:
    return {a: plc["name"] for plc in plcs for a in plc.get("actuators", [])}
