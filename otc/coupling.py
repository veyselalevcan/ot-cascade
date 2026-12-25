"""Coupling sweep: remove loop pipes to make the network less meshed.

Loop pipes are the pipes outside a maximum spanning tree weighted by |baseline mean flow|.
Pumps and valves are always kept in the tree. Loop pipes are removed lowest-flow first.
"""
from __future__ import annotations

from typing import Dict, List

import networkx as nx
import pandas as pd


def loop_pipes(wn, mean_flow: pd.Series) -> List[str]:
    g = nx.MultiGraph()
    g.add_nodes_from(wn.node_name_list)
    for name, link in wn.links():
        w = 1e9 if link.link_type in ("Pump", "Valve") else abs(float(mean_flow.get(name, 0.0)))
        g.add_edge(link.start_node_name, link.end_node_name, key=name, weight=w)
    tree = nx.maximum_spanning_tree(g, weight="weight")
    in_tree = {k for _, _, k in tree.edges(keys=True)}
    loops = [k for _, _, k in g.edges(keys=True) if k not in in_tree]
    return sorted(loops, key=lambda k: abs(float(mean_flow.get(k, 0.0))))


def remove_pipes(wn, pipes: List[str]):
    for p in pipes:
        wn.remove_link(p)
    return wn


def coupling_stats(wn, areas: Dict[str, List[str]]) -> dict:
    g = nx.MultiGraph()
    g.add_nodes_from(wn.node_name_list)
    for name, link in wn.links():
        g.add_edge(link.start_node_name, link.end_node_name)
    rank = g.number_of_edges() - g.number_of_nodes() + nx.number_connected_components(g)
    return {"circuit_rank": int(rank), "n_links": g.number_of_edges()}
