"""QXR: global consistency repair for natural-language claim sets.

Given an inconsistent set of claims, QXR (Query-eXplain-and-Repair) preserves
the largest jointly coherent subset while localizing the compact sources of
inconsistency. It treats an LLM as a noisy set-level consistency oracle,
localizes minimal unsatisfiable subsets (MUSes) with QuickXplain, and repairs
by deleting a small greedy hitting set.

Quickstart (no model required)
------------------------------
>>> from qxr import FactStore, MonotoneOracleCache, qxr_global
>>> from qxr.oracle import MockHiddenConflictOracle
>>> facts = [
...     "The keynote started before the panel.",
...     "The panel started before the networking session.",
...     "The networking session started before the keynote.",
...     "The keynote was in Hall A.",
... ]
>>> store = FactStore.from_facts(facts)
>>> # Hidden cyclic conflict among facts 0, 1, 2.
>>> oracle = MonotoneOracleCache(MockHiddenConflictOracle([[0, 1, 2]]))
>>> result = qxr_global(store.ids(), oracle)
>>> result.converged
True
>>> len(result.removed_ids)   # one deletion breaks the 3-cycle
1

For a real open-weight backend see :class:`qxr.hf.HuggingFaceConsistencyOracle`.
"""

from __future__ import annotations

from .core import (
    FactStore,
    QXRResult,
    deletion_shrink_mus,
    greedy_hitting_set,
    qx_mus,
    qxr,
    qxr_global,
    validate_mus,
)
from .oracle import (
    MockHiddenConflictOracle,
    MonotoneOracleCache,
    TextOracle,
    make_consistency_prompt,
    make_id_oracle_from_text_oracle,
    parse_consistency_response,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    # core
    "FactStore",
    "QXRResult",
    "qx_mus",
    "deletion_shrink_mus",
    "validate_mus",
    "greedy_hitting_set",
    "qxr",
    "qxr_global",
    # oracle
    "TextOracle",
    "MockHiddenConflictOracle",
    "MonotoneOracleCache",
    "make_consistency_prompt",
    "parse_consistency_response",
    "make_id_oracle_from_text_oracle",
]
