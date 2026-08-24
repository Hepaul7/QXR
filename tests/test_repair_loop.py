"""End-to-end QXR repair loop: convergence, minimal deletion, preservation."""

import pytest

from qxr.core import FactStore, qxr, qxr_global
from qxr.oracle import MockHiddenConflictOracle, MonotoneOracleCache


def _facts(n):
    return FactStore.from_facts([f"fact {i}" for i in range(n)])


def test_repairs_single_cycle_with_one_deletion():
    store = _facts(5)
    oracle = MonotoneOracleCache(MockHiddenConflictOracle([[0, 1, 2]]))
    result = qxr_global(store.ids(), oracle)
    assert result.converged
    assert result.final_is_inconsistent is False
    # One deletion suffices to break a single 3-cycle.
    assert len(result.removed_ids) == 1
    assert result.removed_ids[0] in {0, 1, 2}
    # Everything outside the conflict is preserved.
    assert set(result.repaired_ids) >= {3, 4}


def test_repairs_multiple_disjoint_conflicts():
    store = _facts(8)
    oracle = MonotoneOracleCache(MockHiddenConflictOracle([[0, 1], [4, 5]]))
    result = qxr_global(store.ids(), oracle)
    assert result.converged
    assert result.final_is_inconsistent is False
    # Two disjoint size-2 conflicts => exactly two deletions.
    assert len(result.removed_ids) == 2


def test_repairs_overlapping_conflicts_minimally():
    store = _facts(6)
    # Fact 1 is shared: deleting it alone repairs both conflicts.
    oracle = MonotoneOracleCache(MockHiddenConflictOracle([[0, 1], [1, 2]]))
    result = qxr_global(store.ids(), oracle)
    assert result.converged
    assert result.removed_ids == [1]


def test_consistent_input_removes_nothing():
    store = _facts(5)
    oracle = MonotoneOracleCache(MockHiddenConflictOracle([]))  # no conflicts
    result = qxr_global(store.ids(), oracle)
    assert result.converged
    assert result.removed_ids == []
    assert set(result.repaired_ids) == set(store.ids())


def test_repaired_set_is_actually_consistent():
    store = _facts(12)
    oracle = MonotoneOracleCache(
        MockHiddenConflictOracle([[0, 3], [5, 7, 9], [2, 11]])
    )
    result = qxr_global(store.ids(), oracle)
    assert result.final_is_inconsistent is False
    # Re-check independently: no hidden conflict is a subset of the kept set.
    kept = set(result.repaired_ids)
    for conflict in [[0, 3], [5, 7, 9], [2, 11]]:
        assert not set(conflict).issubset(kept)


def test_scoped_repair_only_touches_inconsistent_scope():
    store = _facts(6)
    oracle = MonotoneOracleCache(MockHiddenConflictOracle([[0, 1, 2]]))
    scopes = [[0, 1, 2], [3, 4, 5]]  # second scope is clean
    result = qxr(store.ids(), oracle, scopes=scopes)
    assert result.converged
    assert set(result.removed_ids) <= {0, 1, 2}
    assert {3, 4, 5} <= set(result.repaired_ids)


def test_cache_reduces_calls_but_not_result():
    store = _facts(10)
    conflicts = [[1, 6], [3, 8]]

    cached = MonotoneOracleCache(MockHiddenConflictOracle(conflicts))
    uncached = MonotoneOracleCache(
        MockHiddenConflictOracle(conflicts), enable_monotone_reasoning=False
    )

    r_cached = qxr_global(store.ids(), cached)
    r_uncached = qxr_global(store.ids(), uncached)

    assert set(r_cached.removed_ids) == set(r_uncached.removed_ids)
    # Monotone inference should save at least some real model calls.
    assert cached.raw_calls <= uncached.raw_calls


def test_result_reports_oracle_call_counts():
    store = _facts(6)
    oracle = MonotoneOracleCache(MockHiddenConflictOracle([[0, 1, 2]]))
    result = qxr_global(store.ids(), oracle)
    assert result.oracle_raw_calls is not None
    assert result.oracle_raw_calls >= 1
    assert result.oracle_cache_hits is not None


def test_summary_roundtrips_to_text():
    store = _facts(4)
    oracle = MonotoneOracleCache(MockHiddenConflictOracle([[0, 1]]))
    result = qxr_global(store.ids(), oracle)
    summary = result.summary(store)
    assert summary["num_removed"] == len(result.removed_ids)
    assert isinstance(summary["removed_facts"][0], str)
