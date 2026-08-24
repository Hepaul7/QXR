"""Consistency oracles: the pluggable interface, caching, prompting, and a mock.

Two kinds of oracle, both returning True iff the queried set is inconsistent:
a *text oracle* ``oracle(facts, context)`` over claim strings (real backends
implement this), and an *ID oracle* ``oracle(fact_ids, context_ids)`` over
integer IDs (what :mod:`qxr.core` runs on).

:func:`make_id_oracle_from_text_oracle` adapts one to the other against a
:class:`~qxr.core.FactStore`; :class:`MonotoneOracleCache` deduplicates and
counts model calls.
"""

from __future__ import annotations

import re
from typing import (
    Callable,
    Dict,
    FrozenSet,
    Iterable,
    List,
    Optional,
    Sequence,
    Set,
)

try:  # Python 3.8+ typing.Protocol
    from typing import Protocol, runtime_checkable
except ImportError:  # pragma: no cover
    from typing_extensions import Protocol, runtime_checkable  # type: ignore

from .core import FactStore, IdOracle

__all__ = [
    "TextOracle",
    "make_consistency_prompt",
    "parse_consistency_response",
    "make_id_oracle_from_text_oracle",
    "MonotoneOracleCache",
    "MockHiddenConflictOracle",
]


@runtime_checkable
class TextOracle(Protocol):
    """Structural type for a text-level consistency oracle.

    Any callable ``(facts, context) -> bool`` returning ``True`` iff the union
    is inconsistent satisfies this protocol. Implementations may expose a
    ``raw_calls`` counter.
    """

    def __call__(
        self, facts: List[str], context: Optional[List[str]] = None
    ) -> bool:  # pragma: no cover - interface only
        ...


# =============================================================================
# Prompting and parsing
# =============================================================================

def make_consistency_prompt(
    facts: Sequence[str],
    context: Optional[Sequence[str]] = None,
) -> str:
    """Build a simple, model-agnostic single-token consistency prompt."""
    context = list(context or [])

    background_block = ""
    if context:
        background_block = (
            "Background statements, assumed true:\n"
            + "\n".join(f"- {c}" for c in context)
            + "\n\n"
        )

    facts_block = "\n".join(f"- {f}" for f in facts)

    return (
        "You are a consistency checker.\n\n"
        "Question:\n"
        "Can all of the following statements be simultaneously true?\n\n"
        f"{background_block}Statements:\n"
        f"{facts_block}\n\n"
        "Answer with exactly one word:\n"
        "CONSISTENT or INCONSISTENT\n"
    )


def parse_consistency_response(text: str) -> bool:
    """Parse a model response into a boolean (``True`` iff INCONSISTENT).

    Robust to leading reasoning tags and to the fact that ``"CONSISTENT"`` is a
    substring of ``"INCONSISTENT"`` (matched on word boundaries).

    Raises
    ------
    ValueError
        If no CONSISTENT/INCONSISTENT label is found.
    """
    if not isinstance(text, str):
        text = str(text)

    cleaned = text.strip().upper()
    for tag in ("</REASONING>", "</THINK>"):
        if tag in cleaned:
            cleaned = cleaned.split(tag)[-1].strip()

    match = re.search(r"\b(INCONSISTENT|CONSISTENT)\b", cleaned)
    if not match:
        raise ValueError(f"Unparseable oracle response: {text!r}")
    return match.group(1) == "INCONSISTENT"


# =============================================================================
# Text oracle -> ID oracle adapter
# =============================================================================

def make_id_oracle_from_text_oracle(
    store: FactStore,
    text_oracle: TextOracle,
) -> IdOracle:
    """Adapt a text oracle to an ID oracle against ``store``.

    The returned callable forwards a live ``raw_calls`` count from the
    underlying text oracle when one is available.
    """

    def id_oracle(
        fact_ids: List[int],
        context_ids: Optional[List[int]] = None,
    ) -> bool:
        context_ids = context_ids or []
        return text_oracle(store.texts(fact_ids), store.texts(context_ids))

    class _IdOracle:
        """Callable wrapper exposing the text oracle's ``raw_calls``."""

        def __call__(
            self, fact_ids: List[int], context_ids: Optional[List[int]] = None
        ) -> bool:
            return id_oracle(fact_ids, context_ids)

        @property
        def raw_calls(self):  # pragma: no cover - passthrough
            return getattr(text_oracle, "raw_calls", None)

    return _IdOracle()


# =============================================================================
# Monotone oracle cache
# =============================================================================

class MonotoneOracleCache:
    """Wrap an ID oracle to deduplicate and (optionally) monotone-infer calls.

    Under the monotonicity assumption:

    * a known-inconsistent subset of a query implies the query is inconsistent;
    * a known-consistent superset of a query implies the query is consistent.

    Exposes ``raw_calls`` (real model calls) and ``cache_hits`` so callers can
    report empirical query cost. Set ``enable_monotone_reasoning=False`` for an
    exact-match cache only (closest to the paper's uncached accounting).
    """

    def __init__(
        self,
        oracle_fn: IdOracle,
        *,
        enable_monotone_reasoning: bool = True,
    ):
        self.oracle_fn = oracle_fn
        self.enable_monotone_reasoning = enable_monotone_reasoning
        self.known_inconsistent: Set[FrozenSet[int]] = set()
        self.known_consistent: Set[FrozenSet[int]] = set()
        self.raw_calls: int = 0
        self.cache_hits: int = 0

    def __call__(
        self,
        fact_ids: List[int],
        context_ids: Optional[List[int]] = None,
    ) -> bool:
        context_ids = context_ids or []
        query = frozenset(list(context_ids) + list(fact_ids))

        # The empty set is trivially consistent; never spend a model call on it
        # (matches the paper's "empty set treated as CONSISTENT" convention).
        if not query:
            return False

        if query in self.known_inconsistent:
            self.cache_hits += 1
            return True
        if query in self.known_consistent:
            self.cache_hits += 1
            return False

        if self.enable_monotone_reasoning:
            for known_bad in self.known_inconsistent:
                if known_bad.issubset(query):
                    self.cache_hits += 1
                    self.known_inconsistent.add(query)
                    return True
            for known_good in self.known_consistent:
                if query.issubset(known_good):
                    self.cache_hits += 1
                    self.known_consistent.add(query)
                    return False

        self.raw_calls += 1
        is_inconsistent = self.oracle_fn(list(fact_ids), list(context_ids))
        if is_inconsistent:
            self.known_inconsistent.add(query)
        else:
            self.known_consistent.add(query)
        return is_inconsistent

    def add_known_inconsistent(self, ids: Iterable[int]) -> None:
        self.known_inconsistent.add(frozenset(ids))

    def add_known_consistent(self, ids: Iterable[int]) -> None:
        self.known_consistent.add(frozenset(ids))

    def stats(self) -> Dict[str, int]:
        return {
            "raw_calls": self.raw_calls,
            "cache_hits": self.cache_hits,
            "known_inconsistent": len(self.known_inconsistent),
            "known_consistent": len(self.known_consistent),
        }


# =============================================================================
# Mock oracle (for tests and no-API demos)
# =============================================================================

class MockHiddenConflictOracle:
    """Deterministic monotone oracle defined by hidden conflict sets.

    A query is inconsistent iff it is a superset of at least one hidden
    conflict. Lets the full algorithm and test suite run with no model, no API
    keys, and no GPU. Exposes ``raw_calls``.
    """

    def __init__(self, hidden_conflicts: List[List[int]]):
        self.hidden_conflicts: List[Set[int]] = [set(c) for c in hidden_conflicts]
        self.raw_calls = 0

    def __call__(
        self,
        fact_ids: List[int],
        context_ids: Optional[List[int]] = None,
    ) -> bool:
        context_ids = context_ids or []
        self.raw_calls += 1
        query = set(fact_ids) | set(context_ids)
        return any(conflict.issubset(query) for conflict in self.hidden_conflicts)
