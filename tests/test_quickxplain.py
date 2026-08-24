"""QuickXplain MUS localization: minimality and correctness against known conflicts."""

import itertools

import pytest

from qxr.core import qx_mus, validate_mus, deletion_shrink_mus
from qxr.oracle import MockHiddenConflictOracle


def test_localizes_single_hidden_conflict():
    # Hidden 3-cycle among {0,1,2} embedded in a 6-fact set.
    oracle = MockHiddenConflictOracle([[0, 1, 2]])
    mus = qx_mus(list(range(6)), oracle)
    assert set(mus) == {0, 1, 2}


def test_returns_empty_when_consistent():
    oracle = MockHiddenConflictOracle([[0, 1, 2]])
    # Facts 3,4,5 contain no hidden conflict.
    assert qx_mus([3, 4, 5], oracle) == []


def test_result_is_subset_minimal():
    oracle = MockHiddenConflictOracle([[1, 4, 7]])
    mus = qx_mus(list(range(10)), oracle)
    assert validate_mus(mus, oracle)
    # Removing any element must restore consistency.
    for i in range(len(mus)):
        subset = mus[:i] + mus[i + 1:]
        assert oracle(subset) is False


def test_finds_one_mus_when_several_present():
    # Two disjoint hidden conflicts; qx_mus localizes exactly one minimal set.
    oracle = MockHiddenConflictOracle([[0, 1], [4, 5]])
    mus = qx_mus(list(range(6)), oracle)
    assert set(mus) in ({0, 1}, {4, 5})
    assert validate_mus(mus, oracle)


def test_size_two_conflict():
    oracle = MockHiddenConflictOracle([[2, 5]])
    mus = qx_mus(list(range(8)), oracle)
    assert set(mus) == {2, 5}


@pytest.mark.parametrize("conflict", [[0], [3], [0, 2], [1, 3, 5], [0, 1, 2, 3]])
def test_various_conflict_shapes(conflict):
    oracle = MockHiddenConflictOracle([conflict])
    mus = qx_mus(list(range(6)), oracle)
    assert set(mus) == set(conflict)
    assert validate_mus(mus, oracle)


def test_deletion_shrink_matches_quickxplain_minimality():
    oracle = MockHiddenConflictOracle([[2, 4, 6]])
    mus = deletion_shrink_mus(list(range(8)), oracle)
    assert set(mus) == {2, 4, 6}
    assert validate_mus(mus, oracle)


def test_raises_when_background_already_inconsistent():
    oracle = MockHiddenConflictOracle([[0]])
    # Background {0} is already inconsistent on its own.
    with pytest.raises(ValueError):
        qx_mus([1, 2, 3], oracle, context_ids=[0])


def test_localization_is_efficient_relative_to_set_size():
    # A tiny conflict in a large set should cost far fewer than N calls.
    n = 64
    oracle = MockHiddenConflictOracle([[10, 40]])
    qx_mus(list(range(n)), oracle)
    # QuickXplain is O(k log n); allow generous slack but assert sub-linear-ish.
    assert oracle.raw_calls < n
