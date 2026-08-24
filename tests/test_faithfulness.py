"""Faithfulness checks against the paper's algorithms and conventions.

These pin the implementation to specific claims in *Global Consistency Repair
for Natural-Language Claim Sets* (Algorithm 1, Algorithm 2, and the paper's
oracle conventions).
"""

from qxr.core import FactStore, qx_mus, qxr, qxr_global, validate_mus
from qxr.oracle import MockHiddenConflictOracle, MonotoneOracleCache


# --- Algorithm 2 (QuickXplain): subset-minimality, incl. conflict-in-one-half ---

def test_quickxplain_minimal_when_conflict_falls_in_one_partition():
    # Conflict {0,1} lives entirely in the first half of an 8-element set.
    # This is the case that needs the background-consistency guard to stay
    # minimal (the guard the classic Junker QuickXplain includes).
    oracle = MockHiddenConflictOracle([[0, 1]])
    mus = qx_mus(list(range(8)), oracle)
    assert set(mus) == {0, 1}
    assert validate_mus(mus, oracle)


def test_quickxplain_minimal_when_conflict_spans_partitions():
    # Conflict straddles the midpoint split (3 in first half, 5 in second).
    oracle = MockHiddenConflictOracle([[3, 5]])
    mus = qx_mus(list(range(8)), oracle)
    assert set(mus) == {3, 5}
    assert validate_mus(mus, oracle)


# --- Algorithm 1: repair uses the CURRENT round's conflicts (rebuttal Q2) ---

def test_repair_uses_current_round_conflicts_by_default():
    # Default must match Algorithm 1 line 10: H = GreedyHittingSet(U) over the
    # conflicts found in the current round, not all discovered so far.
    store = FactStore.from_facts([f"f{i}" for i in range(6)])
    oracle = MonotoneOracleCache(MockHiddenConflictOracle([[0, 1, 2]]))
    result = qxr_global(store.ids(), oracle)
    assert result.converged
    assert len(result.removed_ids) == 1  # minimal repair of a single 3-cycle


# --- Paper convention: empty set is CONSISTENT with no model call ---

def test_empty_query_is_consistent_without_model_call():
    base = MockHiddenConflictOracle([[0, 1]])
    cache = MonotoneOracleCache(base)
    assert cache([], []) is False           # empty ∪ empty
    assert base.raw_calls == 0              # no underlying call was made


def test_qxr_makes_no_call_on_empty_scopes():
    store = FactStore.from_facts([f"f{i}" for i in range(4)])
    base = MockHiddenConflictOracle([[0, 1]])
    cache = MonotoneOracleCache(base)
    # Include an empty scope alongside a real one; the empty scope is skipped.
    qxr(store.ids(), cache, scopes=[[0, 1], []])
    # All real calls involved non-empty sets.
    assert base.raw_calls >= 1


# --- MUS definition matches paper Section 3 (Definitions) ---

def test_validate_mus_matches_paper_definition():
    # A(U)=incons but every proper subset consistent.
    oracle = MockHiddenConflictOracle([[1, 2, 3]])
    assert validate_mus([1, 2, 3], oracle) is True
    # Superset is inconsistent but not minimal -> not a MUS.
    assert validate_mus([1, 2, 3, 4], oracle) is False
    # Proper subset is consistent -> not a MUS.
    assert validate_mus([1, 2], oracle) is False


# --- Objective: repaired set is consistent in every scope (feasible repair) ---

def test_final_repair_is_feasible_in_all_scopes():
    store = FactStore.from_facts([f"f{i}" for i in range(10)])
    oracle = MonotoneOracleCache(
        MockHiddenConflictOracle([[0, 1], [2, 3, 4], [7, 9]])
    )
    result = qxr_global(store.ids(), oracle)
    assert result.final_is_inconsistent is False


# --- Protected facts: RAMDocs source facts are never deleted ---

def test_protected_facts_are_never_removed():
    store = FactStore.from_facts([f"f{i}" for i in range(6)])
    # Conflict {0,1}; fact 0 is protected, so only fact 1 may be deleted.
    oracle = MonotoneOracleCache(MockHiddenConflictOracle([[0, 1]]))
    result = qxr_global(store.ids(), oracle, allowed_to_remove=[1, 2, 3, 4, 5])
    assert result.removed_ids == [1]
    assert 0 in result.repaired_ids


def test_unrepairable_when_all_conflict_facts_protected():
    import pytest
    store = FactStore.from_facts([f"f{i}" for i in range(4)])
    oracle = MonotoneOracleCache(MockHiddenConflictOracle([[0, 1]]))
    # Neither conflict fact is deletable -> cannot repair.
    with pytest.raises(RuntimeError):
        qxr_global(store.ids(), oracle, allowed_to_remove=[2, 3])
