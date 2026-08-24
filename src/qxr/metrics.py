"""Keep-set precision/recall/F1 for consistency repair, over integer fact IDs.

Measures how well the retained facts match the gold retained facts — the
preservation objective.
"""

from __future__ import annotations

from typing import Dict, Sequence, Set

__all__ = ["keep_prf1", "keep_prf1_from_removals"]


def _prf1(pred: Set[int], gold: Set[int]) -> Dict[str, float]:
    tp = len(pred & gold)
    precision = tp / len(pred) if pred else (1.0 if not gold else 0.0)
    recall = tp / len(gold) if gold else (1.0 if not pred else 0.0)
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    return {"precision": precision, "recall": recall, "f1": f1, "tp": tp}


def keep_prf1(
    pred_keep: Sequence[int],
    gold_keep: Sequence[int],
) -> Dict[str, float]:
    """P/R/F1 of predicted retained facts against gold retained facts."""
    return _prf1(set(pred_keep), set(gold_keep))


def keep_prf1_from_removals(
    pred_remove: Sequence[int],
    gold_remove: Sequence[int],
    universe: Sequence[int],
) -> Dict[str, float]:
    """Keep-set P/R/F1 derived from deletion sets over a fact ``universe``.

    The kept sets are the complements of the predicted and gold deletions.
    """
    universe_set = set(universe)
    pred_keep = universe_set - (set(pred_remove) & universe_set)
    gold_keep = universe_set - (set(gold_remove) & universe_set)
    return _prf1(pred_keep, gold_keep)
