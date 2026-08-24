"""Command-line runner: evaluate QXR on a JSONL dataset with an HF model.

Usage::

    qxr-run --input data/instances.jsonl \
            --output results/qwen.jsonl \
            --model Qwen/Qwen2.5-7B-Instruct \
            --max-examples 20

Requires the ``hf`` and ``cli`` extras::

    pip install "qxr[all]"

Each output row records the repaired set, the removed set, keep-set P/R/F1
against the gold annotations (when present), and the empirical oracle call
counts (raw model calls and cache hits).
"""

from __future__ import annotations

import argparse
import time
from typing import List, Optional

from .core import FactStore, qxr
from .data import QXRInstance, append_jsonl, read_jsonl
from .metrics import keep_prf1_from_removals
from .oracle import MonotoneOracleCache, make_id_oracle_from_text_oracle


def _build_oracle(model_name: str, max_new_tokens: int):
    from .hf import HuggingFaceConsistencyOracle

    return HuggingFaceConsistencyOracle.from_pretrained(
        model_name, max_new_tokens=max_new_tokens
    )


def run(
    input_path: str,
    output_path: str,
    model_name: str,
    *,
    max_examples: Optional[int] = None,
    max_new_tokens: int = 8,
    enable_monotone_cache: bool = True,
    print_every: int = 1,
) -> None:
    rows = read_jsonl(input_path)
    if max_examples is not None:
        rows = rows[:max_examples]

    text_oracle = _build_oracle(model_name, max_new_tokens)

    for idx, row in enumerate(rows):
        inst = QXRInstance.from_row(row)
        store = inst.store()

        # A fresh cache per instance: call counts are per-instance.
        id_oracle = MonotoneOracleCache(
            make_id_oracle_from_text_oracle(store, text_oracle),
            enable_monotone_reasoning=enable_monotone_cache,
        )

        context_ids: List[int] = []  # context is folded into prompts via the store

        t0 = time.time()
        result = qxr(
            fact_ids=store.ids(),
            oracle_fn=id_oracle,
            scopes=inst.scopes,
            context_ids=context_ids,
        )
        elapsed = time.time() - t0

        out = {
            "id": inst.id,
            "model": model_name,
            "repaired_ids": result.repaired_ids,
            "removed_ids": result.removed_ids,
            "num_conflicts": len(result.discovered_conflicts),
            "converged": result.converged,
            "rounds": result.rounds,
            "oracle_raw_calls": id_oracle.raw_calls,
            "oracle_cache_hits": id_oracle.cache_hits,
            "seconds": round(elapsed, 3),
        }

        if inst.gold_remove or inst.gold_keep:
            out["metrics"] = keep_prf1_from_removals(
                result.removed_ids, inst.gold_remove, store.ids()
            )

        append_jsonl(output_path, out)

        if print_every and idx % print_every == 0:
            msg = (
                f"[{idx + 1}/{len(rows)}] id={inst.id} "
                f"removed={len(result.removed_ids)} "
                f"raw_calls={id_oracle.raw_calls} "
                f"cache_hits={id_oracle.cache_hits}"
            )
            if "metrics" in out:
                msg += f" keepF1={out['metrics']['f1']:.3f}"
            print(msg)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run QXR on a JSONL dataset with an HF model.")
    p.add_argument("--input", required=True, help="Input JSONL of instances.")
    p.add_argument("--output", required=True, help="Output JSONL for results.")
    p.add_argument("--model", required=True, help="Hugging Face model name.")
    p.add_argument("--max-examples", type=int, default=None)
    p.add_argument("--max-new-tokens", type=int, default=8)
    p.add_argument(
        "--no-monotone-cache",
        action="store_true",
        help="Disable monotone cache inference (exact-match cache only).",
    )
    p.add_argument("--print-every", type=int, default=1)
    return p


def main(argv: Optional[List[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    run(
        input_path=args.input,
        output_path=args.output,
        model_name=args.model,
        max_examples=args.max_examples,
        max_new_tokens=args.max_new_tokens,
        enable_monotone_cache=not args.no_monotone_cache,
        print_every=args.print_every,
    )


if __name__ == "__main__":  # pragma: no cover
    main()
