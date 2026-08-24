"""JSONL dataset I/O and instance representation.

Instances follow the schema used in the experiments::

    {
      "id": str,
      "facts": [str],
      "gold_remove": [int],          # gold deletion set (optional)
      "gold_keep": [int],            # gold retained set (optional)
      "scopes": [[int]],             # optional scope family; default {F}
      "context": [str] or [int],     # optional background assumed true
      ...
    }

``gold_keep`` defaults to the complement of ``gold_remove`` over all facts.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .core import FactStore

__all__ = ["QXRInstance", "read_jsonl", "write_jsonl", "append_jsonl"]


@dataclass
class QXRInstance:
    """A single global-consistency-repair instance."""

    id: str
    facts: List[str]
    gold_remove: List[int] = field(default_factory=list)
    gold_keep: List[int] = field(default_factory=list)
    scopes: Optional[List[List[int]]] = None
    context: List[str] = field(default_factory=list)
    raw: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_row(cls, row: Dict[str, Any]) -> "QXRInstance":
        facts = [str(f) for f in row.get("facts", [])]
        n = len(facts)
        gold_remove = [int(i) for i in row.get("gold_remove", [])]

        if "gold_keep" in row and row["gold_keep"] is not None:
            gold_keep = [int(i) for i in row["gold_keep"]]
        else:
            remove_set = set(gold_remove)
            gold_keep = [i for i in range(n) if i not in remove_set]

        # Context may be given as strings or as IDs into ``facts``.
        raw_context = row.get("context", []) or []
        context: List[str] = []
        for c in raw_context:
            context.append(facts[c] if isinstance(c, int) else str(c))

        return cls(
            id=str(row.get("id", "")),
            facts=facts,
            gold_remove=gold_remove,
            gold_keep=gold_keep,
            scopes=row.get("scopes"),
            context=context,
            raw=row,
        )

    def store(self) -> FactStore:
        return FactStore.from_facts(self.facts)


def read_jsonl(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: str, rows: List[Dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def append_jsonl(path: str, row: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
