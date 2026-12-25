import os
import sys
import warnings

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
warnings.filterwarnings("ignore")

from otc.engine import ConsequenceEngine  # noqa: E402
from otc.logic import parse_threshold_logic  # noqa: E402
from otc.plant import build_plant_graph, load_network, load_plcs  # noqa: E402
from otc.scenarios import SCENARIOS  # noqa: E402

INP = os.path.join(ROOT, "data/ctown/ctown_map.inp")
PLCS = os.path.join(ROOT, "data/ctown/ctown_plcs.yaml")


@pytest.fixture(scope="module")
def engine():
    return ConsequenceEngine(load_network(INP), load_plcs(PLCS), horizon_h=48)


def test_logic_parsed():
    logic = parse_threshold_logic(load_network(INP))
    assert len(logic) == 10
    assert logic["PU1"].tank == "T1" and logic["PU1"].open_below == 4.0


def test_net6_case():
    from otc.cases import load_case
    wn, plcs, areas, cfg = load_case("net6")
    logic = parse_threshold_logic(wn)
    # inverted bypass rule is kept so the baseline matches the original file
    assert logic["LINK-1843"].open_above is not None and logic["LINK-1843"].close_below is not None
    assert len(plcs) == 19 and sum(len(p["actuators"]) for p in plcs) == 60
    assert len(areas) == 8


def test_graph_layers():
    g = build_plant_graph(load_network(INP), load_plcs(PLCS))
    layers = {d["layer"] for _, d in g.nodes(data=True)}
    assert layers == {"physical", "control", "cyber", "consequence"}


def test_baseline_has_no_loss(engine):
    sc = SCENARIOS["RPM-2"]
    r = engine.assess(sc, detect_s=sc.start_s + 300, actions=[])
    assert r["baseline"]["loss_eur"] == 0
    assert r["no_action"]["affected_areas"], "forced-off boosters must cause a hazard"


def test_early_rollback_prevents_hazard(engine):
    sc = SCENARIOS["RPM-2"]
    r = engine.assess(sc, detect_s=sc.start_s + 300)
    assert r["recommended"]["option"] == "rollback:PLC3"
    assert r["recommended"]["affected_areas"] == []
