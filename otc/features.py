"""Features for the comparison of information sets. Four information sets:

  graph_reach   topology only: which areas lie downstream of the changed actuators
  static_v2     vulnerability-score style: fixed CVSS x (1 + betweenness), decayed by hop distance;
                independent of what was changed and of the plant state
  local         facts available at the changed device itself: change type and size, its own
                baseline flow, its controlled tank, plus area identity / size; no topology
  graph_dyn     graph + dynamics: flow-weighted source share of each area, redundancy of the
                parallel actuator group (control layer), storage buffer time
"""
from __future__ import annotations

from collections import defaultdict
from typing import Dict, Iterable, List

import networkx as nx
import numpy as np
import pandas as pd

CVSS_PLC = 9.8   # same base score for every PLC (hand-set, unauthenticated access)


class FeatureBuilder:
    def __init__(self, wn, nominal, plc_of, areas: Dict[str, List[str]], mean_flow: pd.Series,
                 max_flow: pd.Series, level_at, expected_mean: pd.Series, horizon_h: float):
        self.wn, self.nominal, self.plc_of, self.areas = wn, nominal, plc_of, areas
        self.horizon_h = horizon_h
        self.level_at = level_at                     # f(tank, t_s) -> level m
        self.nodes = wn.node_name_list
        self.idx = {n: i for i, n in enumerate(self.nodes)}
        self.mean_flow, self.max_flow = mean_flow, max_flow
        self.exp_mean = expected_mean
        # flow-directed edges (time-averaged baseline)
        u, v, q, name = [], [], [], []
        for ln, link in wn.links():
            f = float(mean_flow.get(ln, 0.0))
            if abs(f) < 1e-7:
                continue
            a, b = link.start_node_name, link.end_node_name
            if f < 0:
                a, b = b, a
            u.append(self.idx[a]); v.append(self.idx[b]); q.append(abs(f)); name.append(ln)
        self.eu, self.ev, self.eq = np.array(u), np.array(v), np.array(q)
        self.ename = np.array(name)
        self.inflow = np.bincount(self.ev, weights=self.eq, minlength=len(self.nodes))
        self.dg = nx.DiGraph()
        self.dg.add_nodes_from(self.nodes)
        self.dg.add_edges_from((self.nodes[a], self.nodes[b], {"link": n})
                               for a, b, n in zip(u, v, name))
        # undirected physical graph with actuators as nodes (for the static score)
        ug = nx.Graph()
        for ln, link in wn.links():
            a, b = link.start_node_name, link.end_node_name
            if link.link_type in ("Pump", "Valve"):
                ug.add_edge(a, ln); ug.add_edge(ln, b)
            else:
                ug.add_edge(a, b)
        self.ug = ug
        self.betw = nx.betweenness_centrality(ug, k=200, seed=0)
        self.hops = {a: nx.single_source_shortest_path_length(ug, a) for a in plc_of}
        # control layer: parallel actuator groups = actuators controlled by the same tank
        self.group_of, self.groups = {}, defaultdict(list)
        for a, r in nominal.items():
            if a not in plc_of:          # controlled links that are not actuators (Net6 bypass pipe)
                continue
            self.group_of[a] = r.tank
            self.groups[r.tank].append(a)
        self.capacity = {a: self._capacity(a) for a in plc_of}

    # ----- helpers -----
    def _capacity(self, a):
        link = self.wn.get_link(a)
        if link.link_type == "Pump":
            pts = self.wn.get_curve(link.pump_curve_name).points
            return float(pts[len(pts) // 2][0]) if pts else float(self.max_flow.get(a, 0))
        return float(self.max_flow.get(a, 0))

    def source_share(self, acts: Iterable[str], iters: int = 400) -> np.ndarray:
        """Fraction of the (time-averaged) water at each node that passed through `acts`."""
        is_act = np.isin(self.ename, list(acts))
        s = np.zeros(len(self.nodes))
        with np.errstate(invalid="ignore", divide="ignore"):
            for _ in range(iters):
                src = np.where(is_act, 1.0, s[self.eu])
                num = np.bincount(self.ev, weights=self.eq * src, minlength=len(self.nodes))
                s_new = np.where(self.inflow > 0, num / self.inflow, 0.0)
                if np.max(np.abs(s_new - s)) < 1e-6:
                    s = s_new
                    break
                s = s_new
        return s

    def area_share(self, s: np.ndarray) -> Dict[str, float]:
        out = {}
        for a, js in self.areas.items():
            w = self.exp_mean[js].values
            out[a] = float(np.dot(w, s[[self.idx[j] for j in js]]) / w.sum())
        return out

    def reach(self, acts) -> Dict[str, float]:
        down = set()
        for a in acts:
            end = self.wn.get_link(a).end_node_name
            if self.mean_flow.get(a, 0) < 0:
                end = self.wn.get_link(a).start_node_name
            down |= {end} | nx.descendants(self.dg, end)
        return {ar: float(np.mean([j in down for j in js])) for ar, js in self.areas.items()}

    @staticmethod
    def severity(kind: str) -> float:
        if kind == "forced_closed":
            return 1.0
        if kind == "forced_open":
            return 0.0
        return 1.0 - float(kind.split("_")[1])

    # ----- per scenario -----
    def scenario_features(self, acts: List[str], kind: str, start_h: float) -> List[dict]:
        sev = self.severity(kind)
        reach = self.reach(acts)
        share_all = self.area_share(self.source_share(acts))
        # static score
        stat = {}
        for ar, js in self.areas.items():
            stat[ar] = max(CVSS_PLC / 10 * (1 + self.betw.get(a, 0)) /
                           (1 + min(self.hops[a].get(j, 1e9) for j in js)) for a in acts)
        # graph + dynamics, per parallel group touched
        touched = defaultdict(list)
        for a in acts:
            touched[self.group_of.get(a, a)].append(a)
        red_min, buf_min, m4a = 10.0, 1e3, defaultdict(float)
        for g, changed in touched.items():
            members = self.groups.get(g, changed)
            need = sum(max(self.mean_flow.get(m, 0), 0) for m in members)
            left = sum(self.capacity[m] for m in members if m not in changed)
            red = min(10.0, left / need) if need > 1e-9 else 10.0
            lost = sum(max(self.mean_flow.get(m, 0), 0) for m in changed)
            if g in self.wn.tank_name_list and lost > 1e-9:
                tk = self.wn.get_node(g)
                vol = self.level_at(g, start_h * 3600) * np.pi * tk.diameter ** 2 / 4
                buf = vol / (lost * max(0.0, 1 - red)) / 3600 if red < 1 else 1e3
            else:
                buf = 1e3
            red_min, buf_min = min(red_min, red), min(buf_min, buf)
            sh = self.area_share(self.source_share(changed))
            for ar in self.areas:
                m4a[ar] += sh[ar] * sev * max(0.0, 1 - red) / (1 + buf / self.horizon_h)
        own_flow = sum(abs(self.mean_flow.get(a, 0)) for a in acts)
        tank_vol = sum(self.level_at(self.group_of[a], start_h * 3600) *
                       np.pi * self.wn.get_node(self.group_of[a]).diameter ** 2 / 4
                       for a in acts if a in self.group_of)
        rows = []
        for ar in self.areas:
            rows.append({
                "area": ar,
                # graph_reach
                "f_reach": reach[ar],
                # static_v2
                "f_static": stat[ar],
                # local (no topology)
                "l_sev": sev, "l_forced_open": int(kind == "forced_open"),
                "l_n_act": len(acts), "l_start_h": start_h, "l_own_flow": own_flow,
                "l_tank_vol": tank_vol, "l_area_demand": float(self.exp_mean[self.areas[ar]].sum()),
                **{f"l_act_{a}": int(a in acts) for a in self.plc_of},
                **{f"l_area_{x}": int(x == ar) for x in self.areas},
                # graph + dynamics
                "g_share": share_all[ar], "g_redundancy": red_min, "g_buffer_h": min(buf_min, 1e3),
                "g_m4a": m4a[ar],
            })
        return rows
