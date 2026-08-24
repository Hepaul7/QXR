"""VitaminC / FEVER prompts, instance construction, and evaluation.

Instances are built from the public datasets via ``datasets.load_dataset``
(needs network the first time). The QXR algorithm comes from the ``qxr``
package; this module holds the consistency prompt, the direct-baseline prompt,
the construction, and the best-matching-repair metric.

Unified instance schema (one JSON object per line)::

    {
      "id": str,
      "dataset": "vitaminc" | "fever",
      "facts": [str],                 # ~20-30 claim/evidence strings
      "gold_repairs": [[str, ...]],   # valid minimal removal sets (strings)
      "gold_muses": [[str, ...]]      # localized conflicts, for reference
    }

Repairs/MUSes are stored as the fact *strings* (VitaminC/FEVER are matched by
text, not integer id).
"""

from __future__ import annotations

import re
from itertools import product
from typing import Any, Callable, Dict, List, Optional, Sequence, Set

from qxr import FactStore, MonotoneOracleCache, qxr_global
from qxr.oracle import make_id_oracle_from_text_oracle


# =============================================================================
# Exact subset-consistency oracle prompt (VitaminC/FEVER)
# =============================================================================

def make_consistency_prompt(facts: Sequence[str], context: Optional[Sequence[str]] = None) -> str:
    context = list(context or [])
    ctx_block = (
        f"You are given the following context: {context}\n" if context else ""
    )
    body = "\n".join(f"- {f}" for f in facts)
    return (
        "You are given facts. Decide if they can all be true at once.\n"
        "Assume only what the facts are given, assume this is self-contained with the context\n"
        "Return EXACTLY one token on the first line: CONSISTENT or INCONSISTENT.\n\n"
        "Treat two claims as contradictory only if they cannot be true in the same world; "
        "apparent stylistic or granularity differences are allowed.\n"
        f"{ctx_block}"
        "FACTS TO CHECK:\n" + body + "\n\n"
        "Answer on the first line with CONSISTENT or INCONSISTENT only. "
        "DO NOT MAKE ANY ASSUMPTIONS ONLY CHECK INTERNAL INCONSISTENCY. "
        "EVEN IF IT SEEMS ABSURD IN REAL LIFE ONLY CHECK IF IT IS INCONSISTENT WITHIN THIS SET."
    )


def parse_consistency_response(text: str) -> bool:
    """True iff INCONSISTENT; reads the first line (matches the notebook)."""
    first = re.split(r"[\r\n]", text.strip(), maxsplit=1)[0].strip().upper()
    if "INCONSISTENT" in first:
        return True
    if "CONSISTENT" in first:
        return False
    # Fallback: first CONSISTENT/INCONSISTENT token anywhere.
    m = re.search(r"\b(INCONSISTENT|CONSISTENT)\b", text.upper())
    if m:
        return m.group(1) == "INCONSISTENT"
    return True  # notebook defaults to INCONSISTENT


# =============================================================================
# Direct baseline prompt + parser
# =============================================================================

def make_direct_prompt(facts: Sequence[str]) -> str:
    return (
        "Given these facts, identify which facts are inconsistent with the others.\n"
        "Return ONLY a Python list of the inconsistent facts, nothing else.\n\n"
        'Example output: ["fact 1", "fact 3"]\n\n'
        "Facts:\n" + "\n".join(f"- {f}" for f in facts) + "\n\n"
        "Output only the list:"
    )


def parse_direct_list(text: str, valid: Sequence[str]) -> List[str]:
    """Parse a Python-list-of-strings answer, keeping only known facts."""
    valid_set = set(valid)
    # Try to find a bracketed list and eval it safely.
    m = re.search(r"\[.*\]", text, flags=re.DOTALL)
    if m:
        import ast
        try:
            obj = ast.literal_eval(m.group(0))
            if isinstance(obj, (list, tuple)):
                return [str(x) for x in obj if str(x) in valid_set]
        except Exception:
            pass
    # Fallback: any exact fact string that appears verbatim.
    return [f for f in valid if f in text]


# =============================================================================
# Text oracle over an HF generator (uses the exact prompt above)
# =============================================================================

class VitaminCFeverOracle:
    """Text consistency oracle for VitaminC/FEVER via an HF ``generate`` callable."""

    def __init__(self, generate: Callable[[str, int], str], max_new_tokens: int = 16):
        self._generate = generate
        self.max_new_tokens = max_new_tokens
        self.raw_calls = 0

    def __call__(self, facts: List[str], context: Optional[List[str]] = None) -> bool:
        all_facts = list(context or []) + list(facts)
        if len(all_facts) <= 1:
            return False
        self.raw_calls += 1
        prompt = make_consistency_prompt(all_facts)
        return parse_consistency_response(self._generate(prompt, self.max_new_tokens))


# =============================================================================
# Instance construction from the public datasets
# =============================================================================

def build_vitaminc_instances(
    ds_test,
    num_sets: int = 200,
    num_supports: int = 10,
    seed: int = 0,
) -> List[Dict[str, Any]]:
    """VitaminC: 1 REFUTES claim (+ evidence) mixed with SUPPORTS claim/evidence.

    ``ds_test`` is ``load_dataset("tals/vitaminc")["test"]``. Gold repair = remove
    the refute claim OR its evidence.
    """
    import random

    r = random.Random(seed)
    supports = [
        {"claim": row["claim"], "evidence": row["evidence"]}
        for row in ds_test if row["label"] == "SUPPORTS"
    ]
    refutes = [
        {"claim": row["claim"], "evidence": row["evidence"]}
        for row in ds_test if row["label"] == "REFUTES"
    ]

    out = []
    for i in range(num_sets):
        refute = r.choice(refutes)
        avail = [
            s for s in supports
            if s["claim"] != refute["claim"] and s["evidence"] != refute["evidence"]
        ]
        chosen = r.sample(avail, min(num_supports, len(avail)))

        facts: List[str] = []
        for s in chosen:
            facts.append(s["claim"])
            facts.append(s["evidence"])
        facts.append(refute["claim"])
        facts.append(refute["evidence"])

        out.append({
            "id": f"vitaminc_{i}",
            "dataset": "vitaminc",
            "facts": facts,
            "gold_repairs": [[refute["claim"]], [refute["evidence"]]],
            "gold_muses": [[refute["claim"], refute["evidence"]]],
        })
    return out


def build_fever_instances(
    ds_test,
    num_sets: int = 200,
    min_refutes: int = 0,
    max_refutes: int = 8,
    min_supports: int = 10,
    max_supports: int = 13,
    seed: int = 0,
) -> List[Dict[str, Any]]:
    """FEVER: R refute groups (+evidence) mixed with S supports.

    ``ds_test`` is ``load_dataset("copenlu/fever_gold_evidence")["test"]``. Gold
    repairs = every minimal correction set (per refute group, remove the claim
    or any one of its evidence lines).
    """
    import random

    r = random.Random(seed)

    def ev_strings(evidence) -> List[str]:
        return [f"{ev[0]}: {ev[2]}" for ev in evidence]

    supports = [
        {"claim": row["claim"], "evidence": row["evidence"]}
        for row in ds_test if row["label"] == "SUPPORTS"
    ]
    refutes = [
        {"claim": row["claim"], "evidence": row["evidence"]}
        for row in ds_test if row["label"] == "REFUTES"
    ]

    out = []
    for i in range(num_sets):
        R = min(r.randint(min_refutes, max_refutes), len(refutes))
        S = min(r.randint(min_supports, max_supports), len(supports))
        refute_claims = r.sample(refutes, R)
        support_claims = r.sample(supports, S)

        facts: List[str] = []
        muses: List[List[str]] = []
        choice_spaces: List[List[str]] = []

        for refute in refute_claims:
            c = refute["claim"]
            evs = ev_strings(refute["evidence"])
            facts.append(c)
            facts.extend(evs)
            muses.extend([[c, e] for e in evs])
            choice_spaces.append([c] + evs)  # remove claim OR one evidence

        for s in support_claims:
            facts.append(s["claim"])
            facts.extend(ev_strings(s["evidence"]))

        gold_repairs = []
        if choice_spaces:
            for combo in product(*[range(len(sp)) for sp in choice_spaces]):
                gold_repairs.append(
                    sorted(choice_spaces[g][idx] for g, idx in enumerate(combo))
                )
        else:
            gold_repairs = [[]]  # already consistent: empty repair

        out.append({
            "id": f"fever_{i}",
            "dataset": "fever",
            "facts": facts,
            "gold_repairs": gold_repairs,
            "gold_muses": muses,
        })
    return out


# =============================================================================
# Run QXR / direct on one instance
# =============================================================================

def run_qxr_instance(inst: Dict[str, Any], text_oracle, *, enable_monotone_cache: bool = False):
    store = FactStore.from_facts(inst["facts"])
    id_oracle = MonotoneOracleCache(
        make_id_oracle_from_text_oracle(store, text_oracle),
        enable_monotone_reasoning=enable_monotone_cache,
    )
    result = qxr_global(store.ids(), id_oracle)
    removed = [store.text(i) for i in result.removed_ids]
    return {
        "removed": removed,
        "converged": result.converged,
        "raw_calls": id_oracle.raw_calls,
        "cache_hits": id_oracle.cache_hits,
    }


def run_direct_instance(inst: Dict[str, Any], generate, *, max_new_tokens: int = 256):
    prompt = make_direct_prompt(inst["facts"])
    output = generate(prompt, max_new_tokens)
    removed = parse_direct_list(output, inst["facts"])
    return {"removed": removed, "raw_output": output}


# =============================================================================
# Best-matching-valid-repair metric
# =============================================================================

def _prf(pred: Set[str], gold: Set[str]) -> Dict[str, float]:
    tp = len(pred & gold)
    p = tp / len(pred) if pred else (1.0 if not gold else 0.0)
    r = tp / len(gold) if gold else (1.0 if not pred else 0.0)
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    return {"precision": p, "recall": r, "f1": f1}


def score_instance(inst: Dict[str, Any], pred_remove: Sequence[str]) -> Dict[str, float]:
    """Precision/recall/F1 vs the best-matching valid gold repair (by F1)."""
    pred = set(pred_remove)
    best = {"precision": 0.0, "recall": 0.0, "f1": -1.0}
    for gold in inst["gold_repairs"]:
        s = _prf(pred, set(gold))
        if s["f1"] > best["f1"]:
            best = s
    if best["f1"] < 0:
        best = {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    return best


def aggregate(scores: List[Dict[str, float]]) -> Dict[str, float]:
    """Macro-average P and R over instances; F1 from the averaged P and R."""
    n = len(scores) or 1
    p = sum(s["precision"] for s in scores) / n
    r = sum(s["recall"] for s in scores) / n
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    return {"precision": p, "recall": r, "f1": f1}
