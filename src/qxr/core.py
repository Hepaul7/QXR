"""QXR algorithm: fact storage, MUS localization, hitting-set repair.

No heavy dependencies (no torch / transformers).

Oracle convention. An *ID oracle* is a callable
``oracle_fn(fact_ids, context_ids) -> bool`` returning True iff
``context_ids | fact_ids`` is inconsistent. Facts are integer IDs (see
:class:`FactStore`) so duplicate claim strings never collide in a cache.

Monotonicity. Correctness assumes a monotone consistency function: if U is
inconsistent and U is a subset of S, then S is inconsistent. This holds for
ordinary factual claims, less so for self-referential ones.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    List,
    Optional,
    Sequence,
    Set,
    Tuple,
)

# An ID oracle: (fact_ids, context_ids) -> True iff inconsistent.
IdOracle = Callable[[List[int], Optional[List[int]]], bool]

__all__ = [
    "FactStore",
    "QXRResult",
    "qx_mus",
    "deletion_shrink_mus",
    "validate_mus",
    "greedy_hitting_set",
    "qxr",
    "qxr_global",
]


# =============================================================================
# Fact storage
# =============================================================================

@dataclass(frozen=True)
class FactStore:
    """Stores claim strings with stable integer IDs.

    Working with integer IDs (rather than the raw strings) keeps the oracle
    cache correct even when two claims share identical text.
    """

    facts: Tuple[str, ...]

    @classmethod
    def from_facts(cls, facts: Sequence[str]) -> "FactStore":
        return cls(facts=tuple(str(f) for f in facts))

    def ids(self) -> List[int]:
        return list(range(len(self.facts)))

    def text(self, fact_id: int) -> str:
        return self.facts[fact_id]

    def texts(self, fact_ids: Iterable[int]) -> List[str]:
        return [self.facts[i] for i in fact_ids]

    def __len__(self) -> int:
        return len(self.facts)


@dataclass
class QXRResult:
    """Outcome of a QXR run.

    Attributes
    ----------
    repaired_ids:
        The retained fact set ``F'`` (in original order).
    removed_ids:
        The deleted hitting set ``R``, in the order facts were removed.
    discovered_conflicts:
        Every MUS localized during diagnosis (one entry per localization).
    rounds:
        Number of completed diagnosis-and-repair rounds.
    converged:
        ``True`` iff every scope was judged consistent before ``max_rounds``.
    final_consistency_checked / final_is_inconsistent:
        Whether a final verification pass ran, and its verdict.
    oracle_raw_calls / oracle_cache_hits:
        Real model calls and cache-served calls, if the oracle exposes them.
        Useful for reporting empirical query cost.
    """

    repaired_ids: List[int]
    removed_ids: List[int]
    discovered_conflicts: List[List[int]]
    rounds: int
    converged: bool
    final_consistency_checked: bool
    final_is_inconsistent: Optional[bool]
    oracle_raw_calls: Optional[int] = None
    oracle_cache_hits: Optional[int] = None

    def repaired_facts(self, store: FactStore) -> List[str]:
        return store.texts(self.repaired_ids)

    def removed_facts(self, store: FactStore) -> List[str]:
        return store.texts(self.removed_ids)

    def conflicts_as_text(self, store: FactStore) -> List[List[str]]:
        return [store.texts(conflict) for conflict in self.discovered_conflicts]

    def summary(self, store: FactStore) -> Dict[str, Any]:
        return {
            "converged": self.converged,
            "rounds": self.rounds,
            "num_repaired": len(self.repaired_ids),
            "num_removed": len(self.removed_ids),
            "num_conflicts": len(self.discovered_conflicts),
            "removed_facts": self.removed_facts(store),
            "discovered_conflicts": self.conflicts_as_text(store),
            "final_consistency_checked": self.final_consistency_checked,
            "final_is_inconsistent": self.final_is_inconsistent,
            "oracle_raw_calls": self.oracle_raw_calls,
            "oracle_cache_hits": self.oracle_cache_hits,
        }


# =============================================================================
# QuickXplain MUS localization
# =============================================================================

def qx_mus(
    candidate_ids: List[int],
    oracle_fn: IdOracle,
    context_ids: Optional[List[int]] = None,
) -> List[int]:
    """Localize a subset-minimal inconsistent subset (MUS) via QuickXplain.

    Implements the divide-and-conquer localization of Junker (2004): it finds a
    subset-minimal inconsistent subset ``M`` of ``candidate_ids`` relative to
    ``context_ids`` using ``O(k log n)`` oracle calls, where ``k`` is the size
    of the localized conflict.

    Returns ``[]`` if ``candidate_ids`` is consistent with ``context_ids``.

    Raises
    ------
    ValueError
        If ``context_ids`` alone is already inconsistent (no meaningful MUS).
    """
    if context_ids is None:
        context_ids = []

    candidate_ids = list(candidate_ids)
    context_ids = list(context_ids)

    def inconsistent(c: List[int], b: List[int]) -> bool:
        return oracle_fn(list(c), list(b))

    def qx(c: List[int], b: List[int]) -> List[int]:
        # If the background alone is already inconsistent, C contributes nothing.
        if inconsistent([], b):
            return []
        # If B ∪ C is consistent, no conflict lives inside C relative to B.
        if not inconsistent(c, b):
            return []
        if len(c) == 1:
            return list(c)

        mid = len(c) // 2
        c1 = c[:mid]
        c2 = c[mid:]

        # Mutual-background recursion (QuickXplain).
        d1 = qx(c1, b + c2)
        d2 = qx(c2, b + d1)
        return d1 + d2

    if inconsistent([], context_ids):
        raise ValueError("Background/context is already inconsistent.")
    if not inconsistent(candidate_ids, context_ids):
        return []
    return qx(candidate_ids, context_ids)


def deletion_shrink_mus(
    candidate_ids: List[int],
    oracle_fn: IdOracle,
    context_ids: Optional[List[int]] = None,
) -> List[int]:
    """Alternative MUS localizer by greedy single-element deletion.

    Simpler than QuickXplain and often fine for medium candidate sets, but can
    take ``O(n)`` oracle calls and is worse when a tiny conflict hides inside a
    large candidate set. Provided as a drop-in replacement for :func:`qx_mus`.
    """
    if context_ids is None:
        context_ids = []

    c = list(candidate_ids)

    if oracle_fn([], context_ids):
        raise ValueError("Background/context is already inconsistent.")
    if not oracle_fn(c, context_ids):
        return []

    i = 0
    while i < len(c):
        trial = c[:i] + c[i + 1:]
        if oracle_fn(trial, context_ids):
            c = trial
        else:
            i += 1
    return c


def validate_mus(
    mus_ids: List[int],
    oracle_fn: IdOracle,
    context_ids: Optional[List[int]] = None,
) -> bool:
    """Return ``True`` iff ``mus_ids`` is a genuine MUS relative to context.

    Checks that (1) ``context ∪ mus`` is inconsistent and (2) every
    single-element deletion is consistent. Under monotonicity this certifies
    subset-minimality. Expensive: ``len(mus) + 1`` oracle calls.
    """
    if context_ids is None:
        context_ids = []

    mus_ids = list(mus_ids)
    if not mus_ids:
        return False
    if not oracle_fn(mus_ids, context_ids):
        return False
    for i in range(len(mus_ids)):
        subset = mus_ids[:i] + mus_ids[i + 1:]
        if oracle_fn(subset, context_ids):
            return False
    return True


# =============================================================================
# Greedy hitting set (the repair step)
# =============================================================================

def greedy_hitting_set(
    conflicts: List[List[int]],
    *,
    allowed_to_remove: Optional[Iterable[int]] = None,
) -> List[int]:
    """Greedy hitting set over conflict sets.

    Given conflict sets ``U_1, ..., U_m`` returns a set ``H`` that intersects
    each ``U_i`` (removing at least one fact from every discovered MUS). Uses
    the standard greedy rule (repeatedly pick the fact covering the most
    still-uncovered conflicts), giving the ``1 + ln m`` approximation.

    Parameters
    ----------
    allowed_to_remove:
        If given, only these fact IDs may be selected (e.g. RAMDocs *protected*
        source facts are excluded from deletion). Raises ``RuntimeError`` if a
        conflict cannot be hit using only allowed facts.
    """
    allowed: Optional[Set[int]] = (
        set(allowed_to_remove) if allowed_to_remove is not None else None
    )

    selected: List[int] = []
    uncovered: List[Set[int]] = [set(c) for c in conflicts if c]

    while uncovered:
        coverage: Dict[int, int] = {}
        for conflict in uncovered:
            candidates = conflict if allowed is None else (conflict & allowed)
            for fact_id in candidates:
                coverage[fact_id] = coverage.get(fact_id, 0) + 1
        if not coverage:
            if allowed is not None:
                raise RuntimeError(
                    "A conflict cannot be repaired using only allowed deletions "
                    "(all its facts are protected)."
                )
            break
        best = max(coverage, key=coverage.get)
        selected.append(best)
        uncovered = [conflict for conflict in uncovered if best not in conflict]

    return selected


# =============================================================================
# QXR diagnosis-and-repair loop
# =============================================================================

def qxr(
    fact_ids: List[int],
    oracle_fn: IdOracle,
    *,
    scopes: Optional[List[List[int]]] = None,
    context_ids: Optional[List[int]] = None,
    localizer: Callable[..., List[int]] = qx_mus,
    allowed_to_remove: Optional[Iterable[int]] = None,
    max_rounds: int = 50,
    validate_conflicts: bool = False,
    final_check: bool = True,
    use_current_round_conflicts_only: bool = True,
) -> QXRResult:
    """Run the QXR scoped diagnosis-and-repair loop (paper Algorithm 1).

    Repeatedly: find inconsistent scopes, localize one MUS per scope, remove a
    greedy hitting set over the round's conflicts, and continue until every
    scope is consistent.

    Parameters
    ----------
    fact_ids:
        Full fact set ``F`` as integer IDs.
    oracle_fn:
        ID oracle returning ``True`` iff inconsistent. Wrap it in a
        :class:`~qxr.oracle.MonotoneOracleCache` to cut and count model calls.
    scopes:
        Scope family ``C = {C_1, ..., C_m}``. If ``None``, the fully global
        scope ``C = {F}`` is used (the paper's main setting).
    context_ids:
        Background facts assumed true.
    localizer:
        MUS-localization routine; defaults to :func:`qx_mus` (QuickXplain).
        Swap in :func:`deletion_shrink_mus` to compare.
    allowed_to_remove:
        If given, only these fact IDs may be deleted during repair. Use it for
        settings with *protected* facts that must be retained (e.g. RAMDocs
        source evidence). Defaults to allowing every fact.
    validate_conflicts:
        If ``True``, assert each localized MUS is genuinely minimal (expensive).
    final_check:
        If ``True``, run one final consistency pass over the repaired scopes.
    use_current_round_conflicts_only:
        ``True`` (default) matches Algorithm 1: the hitting set is computed over
        conflicts found in the *current* round. ``False`` accumulates all
        conflicts discovered so far.
    """
    if context_ids is None:
        context_ids = []

    fact_ids = list(fact_ids)
    scopes = [list(fact_ids)] if scopes is None else [list(s) for s in scopes]

    if oracle_fn([], context_ids):
        raise ValueError("Background/context is already inconsistent.")

    retained: Set[int] = set(fact_ids)
    removed: List[int] = []
    discovered_conflicts: List[List[int]] = []

    converged = False
    rounds_completed = 0

    for round_idx in range(max_rounds):
        rounds_completed = round_idx

        current_scopes = [[fid for fid in scope if fid in retained] for scope in scopes]
        inconsistent_scopes = [
            scope for scope in current_scopes
            if scope and oracle_fn(scope, context_ids)
        ]

        if not inconsistent_scopes:
            converged = True
            break

        round_conflicts: List[List[int]] = []
        for scope in inconsistent_scopes:
            mus = localizer(scope, oracle_fn, context_ids=context_ids)
            if not mus:
                raise RuntimeError(
                    "Oracle judged a scope inconsistent, but localization returned empty."
                )
            if validate_conflicts and not validate_mus(mus, oracle_fn, context_ids):
                raise RuntimeError(f"Localized set is not a valid MUS: {mus}")
            round_conflicts.append(mus)
            discovered_conflicts.append(mus)

        repair_basis = (
            round_conflicts if use_current_round_conflicts_only else discovered_conflicts
        )
        hitting_set = greedy_hitting_set(
            repair_basis, allowed_to_remove=allowed_to_remove
        )
        if not hitting_set:
            raise RuntimeError("Greedy hitting set returned empty despite conflicts.")

        for fid in hitting_set:
            if fid in retained:
                retained.remove(fid)
                removed.append(fid)
    else:
        rounds_completed = max_rounds

    repaired_ids = [fid for fid in fact_ids if fid in retained]

    final_is_inconsistent: Optional[bool] = None
    if final_check:
        final_scopes = [[fid for fid in scope if fid in retained] for scope in scopes]
        final_is_inconsistent = any(
            bool(scope) and oracle_fn(scope, context_ids) for scope in final_scopes
        )
        if final_is_inconsistent:
            converged = False

    return QXRResult(
        repaired_ids=repaired_ids,
        removed_ids=removed,
        discovered_conflicts=discovered_conflicts,
        rounds=rounds_completed,
        converged=converged,
        final_consistency_checked=final_check,
        final_is_inconsistent=final_is_inconsistent,
        oracle_raw_calls=getattr(oracle_fn, "raw_calls", None),
        oracle_cache_hits=getattr(oracle_fn, "cache_hits", None),
    )


def qxr_global(
    fact_ids: List[int],
    oracle_fn: IdOracle,
    *,
    context_ids: Optional[List[int]] = None,
    localizer: Callable[..., List[int]] = qx_mus,
    allowed_to_remove: Optional[Iterable[int]] = None,
    max_rounds: int = 50,
    validate_conflicts: bool = False,
    final_check: bool = True,
) -> QXRResult:
    """Convenience wrapper for the fully global scope ``C = {F}``."""
    return qxr(
        fact_ids=fact_ids,
        oracle_fn=oracle_fn,
        scopes=[list(fact_ids)],
        context_ids=context_ids,
        localizer=localizer,
        allowed_to_remove=allowed_to_remove,
        max_rounds=max_rounds,
        validate_conflicts=validate_conflicts,
        final_check=final_check,
    )
