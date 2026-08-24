"""Greedy hitting-set solver: coverage and small-cardinality behavior."""

from qxr.core import greedy_hitting_set


def _is_hitting_set(h, conflicts):
    hs = set(h)
    return all(hs & set(c) for c in conflicts if c)


def test_hits_every_conflict():
    conflicts = [[0, 1], [1, 2], [3, 4]]
    h = greedy_hitting_set(conflicts)
    assert _is_hitting_set(h, conflicts)


def test_shared_element_is_preferred():
    # Fact 1 appears in two of three conflicts; greedy should pick it first,
    # yielding a hitting set of size 2 (not 3).
    conflicts = [[0, 1], [1, 2], [3, 4]]
    h = greedy_hitting_set(conflicts)
    assert 1 in h
    assert len(h) == 2


def test_disjoint_conflicts_need_one_each():
    conflicts = [[0, 1], [2, 3], [4, 5]]
    h = greedy_hitting_set(conflicts)
    assert _is_hitting_set(h, conflicts)
    assert len(h) == 3


def test_empty_conflicts_gives_empty_set():
    assert greedy_hitting_set([]) == []
    assert greedy_hitting_set([[]]) == []


def test_single_common_element_covers_all():
    conflicts = [[9, 0], [9, 1], [9, 2], [9, 3]]
    h = greedy_hitting_set(conflicts)
    assert h == [9]


def test_nested_conflicts():
    conflicts = [[0, 1, 2], [1], [1, 2]]
    h = greedy_hitting_set(conflicts)
    assert _is_hitting_set(h, conflicts)
    assert h == [1]
