"""Compare candidate networks for a replication (reads .inp files only, runs no simulation).

usage: python analysis/network_survey.py <file.inp> [...]
"""
import os
import sys

import networkx as nx
import wntr


def survey(path):
    wn = wntr.network.WaterNetworkModel(path)
    g = nx.Graph(wn.to_graph().to_undirected())     # parallel links merged
    n, m = g.number_of_nodes(), g.number_of_edges()
    rank = m - n + nx.number_connected_components(g)
    bridges = sum(1 for _ in nx.bridges(g))
    demand = sum(1 for _, j in wn.junctions() if any(d.base_value > 0 for d in j.demand_timeseries_list))
    tank_pumps, tanks, pumps_ctl = 0, set(), set()
    for _, c in wn.controls():
        cond = str(c.condition)
        for t in wn.tank_name_list:
            if f"'{t}'" in cond or f" {t} " in f" {cond} ":
                for a in c.actions():
                    name = getattr(a.target()[0], "name", None)
                    if name in wn.pump_name_list:
                        tanks.add(t)
                        pumps_ctl.add(name)
    o = wn.options
    return {"net": os.path.basename(path), "junctions": wn.num_junctions, "demand_j": demand,
            "tanks": wn.num_tanks, "reservoirs": wn.num_reservoirs, "pumps": wn.num_pumps,
            "valves": wn.num_valves, "controls": wn.num_controls, "control_tanks": len(tanks),
            "tank_pumps": len(pumps_ctl), "rank": rank, "rank_per_100_nodes": round(100 * rank / n, 1),
            "bridge_share": round(bridges / m, 2), "duration_h": o.time.duration / 3600,
            "step_min": o.time.hydraulic_timestep / 60, "headloss": o.hydraulic.headloss,
            "demand_model": o.hydraulic.demand_model}


if __name__ == "__main__":
    for p in sys.argv[1:]:
        try:
            print(survey(p))
        except Exception as e:  # report and continue with the next file
            print({"net": os.path.basename(p), "error": repr(e)[:200]})
