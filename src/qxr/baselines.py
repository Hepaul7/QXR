"""Direct all-at-once baseline: prompt the model once over the full claim set
and keep the subset it returns.

Backend-agnostic: pass any "selector" callable, so the same model can power both
QXR and the baseline.
"""

from __future__ import annotations

from typing import Callable, List, Optional, Sequence

from .core import FactStore

__all__ = ["direct_all_at_once", "DirectSelector"]

# A selector prompts a model with the full claim set and returns the IDs it
# chooses to keep. Backends implement this (e.g. via an HF chat call).
DirectSelector = Callable[[List[str]], List[int]]


def direct_all_at_once(
    store: FactStore,
    selector: DirectSelector,
    *,
    fact_ids: Optional[Sequence[int]] = None,
) -> List[int]:
    """Run the direct all-at-once baseline and return retained (kept) IDs.

    Parameters
    ----------
    store:
        The :class:`~qxr.core.FactStore` holding the claims.
    selector:
        Callable mapping the list of claim strings to the indices (into the
        given ``fact_ids``) the model chooses to keep.
    fact_ids:
        Subset of IDs to consider; defaults to all IDs in ``store``.

    Returns
    -------
    Sorted list of retained fact IDs.
    """
    ids = list(store.ids() if fact_ids is None else fact_ids)
    texts = store.texts(ids)

    kept_local = selector(texts)
    kept_ids = {ids[i] for i in kept_local if 0 <= i < len(ids)}
    return sorted(kept_ids)
