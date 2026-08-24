"""Tests for the run/ harnesses under a perfect oracle (no model, no downloads).

Pins the VitaminC/FEVER best-matching-repair metric and the RAMDocs keep-set
metric.
"""

import os
import sys

import pytest

RUN_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "run")
if RUN_DIR not in sys.path:
    sys.path.insert(0, RUN_DIR)

vf = pytest.importorskip("vitaminc_fever")
rd = pytest.importorskip("ramdocs")


def _perfect_oracle(muses):
    mus_sets = [set(m) for m in muses]

    def oracle(facts, context=None):
        s = set(context or []) | set(facts)
        return any(m.issubset(s) for m in mus_sets)

    oracle.raw_calls = 0
    return oracle


# --- VitaminC/FEVER string-based harness + best-matching-repair metric ---

def test_vitaminc_perfect_oracle_scores_one():
    inst = {
        "id": "vc", "facts": ["S1", "S1e", "R claim", "R ev"],
        "gold_repairs": [["R claim"], ["R ev"]],
        "gold_muses": [["R claim", "R ev"]],
    }
    q = vf.run_qxr_instance(inst, _perfect_oracle(inst["gold_muses"]))
    s = vf.score_instance(inst, q["removed"])
    assert s["f1"] == 1.0
    assert q["converged"]


def test_fever_best_matching_repair_selects_valid_combo():
    inst = {
        "id": "fv",
        "facts": ["A", "Ae1", "Ae2", "B", "Be1", "Sc", "Se"],
        "gold_repairs": [sorted(x) for x in [
            ["A", "B"], ["A", "Be1"], ["Ae1", "B"], ["Ae1", "Be1"],
            ["Ae2", "B"], ["Ae2", "Be1"],
        ]],
        "gold_muses": [["A", "Ae1"], ["A", "Ae2"], ["B", "Be1"]],
    }
    q = vf.run_qxr_instance(inst, _perfect_oracle(inst["gold_muses"]))
    s = vf.score_instance(inst, q["removed"])
    # A minimal repair removes exactly one fact per refute group -> matches a gold combo.
    assert s["f1"] == 1.0


def test_score_penalizes_over_removal():
    inst = {"id": "x", "facts": ["a", "b", "c"], "gold_repairs": [["a"]], "gold_muses": [["a", "b"]]}
    s = vf.score_instance(inst, ["a", "c"])  # removed an extra fact
    assert s["recall"] == 1.0
    assert s["precision"] < 1.0


def test_aggregate_macro_average():
    scores = [
        {"precision": 1.0, "recall": 1.0, "f1": 1.0},
        {"precision": 0.5, "recall": 1.0, "f1": 0.667},
    ]
    agg = vf.aggregate(scores)
    assert agg["precision"] == 0.75
    assert agg["recall"] == 1.0


# --- RAMDocs id-based harness + keep-set metric under a perfect oracle ---

def test_ramdocs_perfect_oracle_repairs_consistently():
    inst = {
        "id": "r", "facts": [f"f{i}" for i in range(6)],
        "deletable_ids": [0, 1, 2, 3, 4, 5], "protected_ids": [],
        "gold_remove": [1], "gold_conflicts": [{"all_ids": [0, 1]}],
    }
    index = {f: i for i, f in enumerate(inst["facts"])}
    from qxr.oracle import MockHiddenConflictOracle
    base = MockHiddenConflictOracle([[0, 1]])

    def text_oracle(facts, context=None):
        ids = [index[f] for f in list(context or []) + list(facts)]
        return base(ids, [])
    text_oracle.raw_calls = 0

    out = rd.run_qxr_instance(inst, text_oracle, enable_monotone_cache=True)
    counts = rd.instance_counts(inst, out["removed"])
    # Exactly one fact removed to break the {0,1} conflict.
    assert len(out["removed"]) == 1
    assert counts["gold"] == 5          # 5 gold-keep facts (6 total, 1 gold-removed)
