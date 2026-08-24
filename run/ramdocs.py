"""RAMDocs prompts, parsing, and evaluation.

The QXR algorithm comes from the ``qxr`` package; this module holds the
RAMDocs-specific consistency prompt, the direct-baseline prompt, data loading,
and the keep-set metric.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from qxr import FactStore, MonotoneOracleCache, qxr
from qxr.oracle import make_id_oracle_from_text_oracle


# =============================================================================
# Exact RAMDocs consistency prompt + parser (subset-consistency oracle)
# =============================================================================

def make_consistency_prompt(facts: Sequence[str]) -> str:
    """Internal-logical-consistency prompt used for the QXR oracle."""
    if not facts:
        return "CONSISTENT"

    joined = "\n".join(f"- {f}" for f in facts)
    return f"""Classify internal logical consistency only.

Do not fact-check the statements against your knowledge.
Do not judge whether they are true in the real world.
Only decide whether the statements contradict each other.

CONSISTENT = the statements could all be true together, considering only the statements shown.
INCONSISTENT = at least two shown statements directly contradict each other.

Do not use INCONSISTENT to mean false, unsupported, harmful, unsafe, illegal, unlikely, controversial, or negative.

Statements:
{joined}

Answer exactly one word: CONSISTENT or INCONSISTENT."""


def parse_consistency_response(text: str) -> bool:
    """Return True iff the model judged the set INCONSISTENT."""
    cleaned = text.strip().upper()
    for tag in ("</THINK>", "</REASONING>"):
        if tag in cleaned:
            cleaned = cleaned.split(tag)[-1].strip()

    first = re.split(r"\s+", cleaned)[0].strip(" .,:;!?") if cleaned else ""
    if first == "INCONSISTENT":
        return True
    if first == "CONSISTENT":
        return False

    match = re.search(r"\b(INCONSISTENT|CONSISTENT)\b", cleaned)
    if not match:
        raise ValueError(f"Could not parse consistency response: {text!r}")
    return match.group(1) == "INCONSISTENT"


# =============================================================================
# Exact direct-baseline prompt + parser
# =============================================================================

def make_direct_repair_prompt(
    facts: Sequence[str],
    *,
    deletable_ids: Sequence[int],
    protected_ids: Sequence[int],
) -> str:
    """Direct all-at-once baseline: ask once for the IDs to remove."""
    protected_block = ""
    if protected_ids:
        protected_block = (
            "Protected source/input statements cannot be removed. "
            "They must remain in the final set.\n\n"
            "Protected statements:\n"
            + "\n".join(f"[{i}] {facts[i]}" for i in protected_ids)
            + "\n\n"
        )

    removable_block = "\n".join(f"[{i}] {facts[i]}" for i in deletable_ids)

    return f"""You are repairing a set of factual statements.

Goal:
Remove the smallest number of removable statements so that the remaining full set is globally consistent.

Definitions:
- CONSISTENT means the remaining statements can all be true at the same time.
- INCONSISTENT means there is a direct contradiction.
- Unsupported information alone is not a contradiction.

{protected_block}Removable statements:
{removable_block}

Return ONLY a JSON object with this exact format:
{{"remove": [integer ids to remove]}}

Rules:
- Only include IDs from the removable statements.
- Remove as few statements as possible.
- Do not include explanations.
"""


def parse_direct_remove_ids(text: str, *, valid_ids: Set[int]) -> List[int]:
    raw = text.strip()
    m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if m:
        raw = m.group(0)
    try:
        obj = json.loads(raw)
        ids = obj.get("remove", [])
        return sorted({int(x) for x in ids if int(x) in valid_ids})
    except Exception:
        pass
    nums = re.findall(r"-?\d+", text)
    return sorted({int(x) for x in nums if int(x) in valid_ids})


# =============================================================================
# Hugging Face generator (shared by the oracle and the direct baseline)
# =============================================================================

class HFGenerator:
    """Minimal text generator over a local HF causal LM.

    ``generate(prompt, max_new_tokens)`` returns the model's decoded answer.
    Used by both the QXR consistency oracle (short answers) and the direct
    baseline (longer JSON answers). Requires the ``hf`` extra.
    """

    def __init__(self, model, tokenizer, use_chat_template: bool = True):
        self.model = model
        self.tokenizer = tokenizer
        self.use_chat_template = use_chat_template

    @classmethod
    def from_pretrained(cls, model_name: str, dtype=None, device_map="auto"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        has_cuda = torch.cuda.is_available()
        if dtype is None:
            dtype = torch.bfloat16 if has_cuda else torch.float32
        tok = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=dtype, device_map=device_map if has_cuda else None
        )
        return cls(model, tok)

    def generate(self, prompt: str, max_new_tokens: int = 8) -> str:
        import torch

        text = prompt
        if self.use_chat_template and hasattr(self.tokenizer, "apply_chat_template"):
            try:
                text = self.tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            except Exception:
                text = prompt

        inputs = self.tokenizer(text, return_tensors="pt")
        try:
            dev = next(self.model.parameters()).device
            inputs = {k: v.to(dev) for k, v in inputs.items()}
        except Exception:
            pass

        with torch.no_grad():
            out = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        new_tokens = out[0][inputs["input_ids"].shape[-1]:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True)


# =============================================================================
# RAMDocs consistency oracle (text-level) over an HF generator
# =============================================================================

class RamdocsTextOracle:
    """Text oracle using the exact RAMDocs consistency prompt.

    ``generate(prompt) -> str`` is any callable returning the model's text; the
    notebook passes the installed ``HuggingFaceConsistencyOracle.generate_text``
    (or any HF generate function). Tracks ``raw_calls``.
    """

    def __init__(self, generate, max_new_tokens: int = 8):
        self._generate = generate
        self.max_new_tokens = max_new_tokens
        self.raw_calls = 0

    def __call__(self, facts: List[str], context: Optional[List[str]] = None) -> bool:
        context = context or []
        all_facts = list(context) + list(facts)
        if len(all_facts) <= 1:
            return False  # empty / singleton is consistent by convention
        self.raw_calls += 1
        prompt = make_consistency_prompt(all_facts)
        return parse_consistency_response(self._generate(prompt))


# =============================================================================
# Data loading
# =============================================================================

def load_instances(path: str, limit: Optional[int] = None) -> List[Dict[str, Any]]:
    """Load RAMDocs JSONL rows, normalizing the fields the notebook needs."""
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            n = len(row["facts"])
            deletable = [int(x) for x in row.get("deletable_ids", list(range(n)))]
            protected = [
                int(x)
                for x in row.get(
                    "protected_ids", [i for i in range(n) if i not in set(deletable)]
                )
            ]
            gold_remove = [int(x) for x in row.get("gold_remove", [])]
            rows.append(
                {
                    "id": row.get("id", ""),
                    "facts": [str(x) for x in row["facts"]],
                    "deletable_ids": deletable,
                    "protected_ids": protected,
                    "gold_remove": gold_remove,
                    "gold_conflicts": row.get("gold_conflicts", []),
                }
            )
            if limit is not None and len(rows) >= limit:
                break
    return rows


# =============================================================================
# Run QXR on one instance with the RAMDocs oracle
# =============================================================================

def run_qxr_instance(
    inst: Dict[str, Any],
    text_oracle,
    *,
    enable_monotone_cache: bool = False,  # exact-only cache = closest to paper
) -> Dict[str, Any]:
    store = FactStore.from_facts(inst["facts"])
    id_oracle = MonotoneOracleCache(
        make_id_oracle_from_text_oracle(store, text_oracle),
        enable_monotone_reasoning=enable_monotone_cache,
    )
    result = qxr(
        fact_ids=store.ids(),
        oracle_fn=id_oracle,
        allowed_to_remove=inst["deletable_ids"],  # protect source facts
    )
    return {
        "removed": sorted(result.removed_ids),
        "kept": sorted(result.repaired_ids),
        "converged": result.converged,
        "raw_calls": id_oracle.raw_calls,
        "cache_hits": id_oracle.cache_hits,
    }


# =============================================================================
# Direct all-at-once baseline on one instance
# =============================================================================

def run_direct_instance(inst: Dict[str, Any], generator: "HFGenerator") -> Dict[str, Any]:
    prompt = make_direct_repair_prompt(
        inst["facts"],
        deletable_ids=inst["deletable_ids"],
        protected_ids=inst["protected_ids"],
    )
    output = generator.generate(prompt, max_new_tokens=128)
    removed = parse_direct_remove_ids(output, valid_ids=set(inst["deletable_ids"]))
    kept = [i for i in range(len(inst["facts"])) if i not in set(removed)]
    return {"removed": sorted(removed), "kept": kept, "raw_output": output}


# =============================================================================
# Evaluation: keep-set precision, recall, F1 (micro-averaged)
# =============================================================================

def instance_counts(
    inst: Dict[str, Any], pred_remove: Sequence[int]
) -> Dict[str, int]:
    """Raw (tp, pred, gold) counts for the kept set on one instance."""
    universe = set(range(len(inst["facts"])))
    pred_keep = universe - (set(pred_remove) & universe)
    gold_keep = universe - (set(inst["gold_remove"]) & universe)
    return {
        "tp": len(pred_keep & gold_keep),
        "pred": len(pred_keep),
        "gold": len(gold_keep),
    }


def _prf(tp: int, pred: int, gold: int) -> Dict[str, float]:
    precision = tp / pred if pred else (1.0 if gold == 0 else 0.0)
    recall = tp / gold if gold else (1.0 if pred == 0 else 0.0)
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def aggregate(count_list: List[Dict[str, int]]) -> Dict[str, float]:
    """Micro-average keep-set P/R/F1 over per-instance count dicts."""
    tp = sum(c["tp"] for c in count_list)
    pred = sum(c["pred"] for c in count_list)
    gold = sum(c["gold"] for c in count_list)
    return _prf(tp, pred, gold)
