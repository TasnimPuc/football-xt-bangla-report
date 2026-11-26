"""Offline tests for the notebook: every code cell compiles, and the core functions (shot geometry, xT zones,
Bangla number check) behave correctly. No network, no GPU."""
import ast
import json
import math
import re
from pathlib import Path

import nbformat
import numpy as np

NB = Path(__file__).resolve().parents[1] / "notebooks" / "football_xt_bangla_report.ipynb"
WANT = {"_in_triangle", "shot_features", "zone", "allowed_numbers", "check_numbers", "template_report"}
CONSTS = {"POSTS", "SET_PIECES", "NX", "NY", "BN"}


def _code_cells():
    for c in nbformat.read(NB, 4).cells:
        if c.cell_type == "code":
            yield "\n".join(l for l in c.source.splitlines() if not l.lstrip().startswith(("!", "%")))


def _namespace():
    ns = {"np": np, "math": math, "re": re, "json": json}
    for src in _code_cells():
        tree = ast.parse(src)
        for node in tree.body:
            names = {t.id for t in getattr(node, "targets", []) if isinstance(t, ast.Name)}
            for t in getattr(node, "targets", []):
                if isinstance(t, ast.Tuple):
                    names |= {e.id for e in t.elts if isinstance(e, ast.Name)}
            if (isinstance(node, ast.FunctionDef) and node.name in WANT) or names & CONSTS:
                exec(compile(ast.Module([node], []), "nb", "exec"), ns)
    return ns


def test_all_cells_compile():
    for src in _code_cells():
        compile(src, "cell", "exec")


def test_shot_geometry():
    ns = _namespace()
    assert ns["_in_triangle"]((110, 40), (100, 40), *ns["POSTS"])          # between shooter and goal
    assert not ns["_in_triangle"]((110, 60), (100, 40), *ns["POSTS"])
    e = {"location": [108, 40], "play_pattern": {"name": "Regular Play"},
         "shot": {"body_part": {"name": "Right Foot"}, "type": {"name": "Open Play"},
                  "freeze_frame": [{"location": [114, 40], "teammate": False, "position": {"name": "Center Back"}},
                                   {"location": [119, 40], "teammate": False, "position": {"name": "Goalkeeper"}}]}}
    f = ns["shot_features"](e, {})
    assert abs(f["distance"] - 12) < 1e-9 and f["n_def_cone"] == 1 and f["gk_in_cone"] == 1
    assert f["angle"] > ns["shot_features"]({**e, "location": [90, 40]}, {})["angle"]   # closer -> wider angle


def test_xt_zones():
    z = _namespace()["zone"]
    assert z(0, 0) == 0 and z(119.9, 79.9) == 16 * 12 - 1 and z(120, 80) == 16 * 12 - 1


def test_bangla_number_check():
    ns = _namespace()
    facts = {"score": {"A": 3, "B": 3}, "goals": [{"minute": 23, "xg": 0.75}], "team_stats": {"A": {"xG (ours)": 2.58}}}
    assert ns["check_numbers"]("এ ৩-৩, ২৩ মিনিটে, xG ২.৫৮", facts)["passed"]
    bad = ns["check_numbers"]("২৫ মিনিটে xG ৩.১২", facts)
    assert not bad["passed"] and bad["unsupported"] == ["25", "3.12"]


def test_template_report_passes_its_own_check():
    ns = _namespace()
    facts = {"home": "A", "away": "B", "competition": "Cup 2022", "stage": "Final", "date": "2022-12-18",
             "score": {"A": 1, "B": 0}, "penalty_shootout": None,
             "goals": [{"minute": 23, "team": "A", "scorer": "X", "penalty": False}],
             "team_stats": {t: {"xG (ours)": 1.2, "shots": 10, "pass accuracy %": 80.5} for t in ("A", "B")},
             "top_xt_players": [{"player": "X", "team": "A", "xt_added": 0.19}]}
    txt = ns["template_report"](facts)
    assert "=====FACEBOOK=====" in txt and ns["check_numbers"](txt, facts)["passed"]
