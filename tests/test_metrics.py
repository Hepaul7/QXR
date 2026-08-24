"""Keep-set precision, recall, and F1."""

from qxr.metrics import keep_prf1, keep_prf1_from_removals


def test_perfect_keep():
    scores = keep_prf1([2, 3, 4], [2, 3, 4])
    assert scores["precision"] == 1.0
    assert scores["recall"] == 1.0
    assert scores["f1"] == 1.0


def test_over_removal_hurts_keep_recall():
    # Removed {0,1} but gold removes only {0}: we dropped a gold-keep fact,
    # so keep-recall falls (we kept fewer of the facts we should have).
    universe = list(range(5))          # {0,1,2,3,4}
    s = keep_prf1_from_removals(pred_remove=[0, 1], gold_remove=[0], universe=universe)
    # pred keeps {2,3,4}, gold keeps {1,2,3,4}
    assert s["precision"] == 1.0       # everything kept is gold-kept
    assert s["recall"] == 0.75         # kept 3 of 4 gold-keep facts


def test_under_removal_hurts_keep_precision():
    universe = list(range(5))
    # Removed nothing, gold removes {0}: we kept a fact that should be dropped.
    s = keep_prf1_from_removals(pred_remove=[], gold_remove=[0], universe=universe)
    assert s["recall"] == 1.0          # kept all gold-keep facts
    assert s["precision"] < 1.0        # but also kept fact 0 (a false keep)


def test_empty_universe_edge():
    s = keep_prf1_from_removals(pred_remove=[], gold_remove=[], universe=[])
    assert s["f1"] == 1.0
