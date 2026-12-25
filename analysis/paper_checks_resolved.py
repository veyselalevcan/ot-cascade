"""Repeat analysis/paper_checks.py for C-Town after the stricter solver runs.

Same code and checks, read from results/ctown_resolved and written there, so the
earlier results/paper_checks/ctown.json stays as it is.
"""
import builtins
import os

import paper_checks as pc
import harm_definition_eval as ev

OUT = os.path.join(ev.ROOT, "results", "ctown_resolved")
TARGET = os.path.join(OUT, "paper_checks.json")

ev.STORED["ctown"] = "ctown_resolved"
ev.res_dir = lambda case: OUT
# the only file paper_checks writes is its result; send it to TARGET
pc.open = lambda p, mode="r", **k: builtins.open(TARGET if "w" in mode else p, mode, **k)

if __name__ == "__main__":
    pc.main("ctown")
    print("written:", TARGET)
