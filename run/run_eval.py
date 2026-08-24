"""Run QXR and the direct baseline on a JSONL of instances with an HF model.

Works on instance files built by ``build_datasets.py`` (VitaminC / FEVER) or on
the RAMDocs data. The dataset is auto-detected from each row's ``dataset`` field.
Prints QXR and direct precision/recall/F1, and the average model calls per
instance for QXR.

    python run/run_eval.py --input data/vitaminc.jsonl \
        --model Qwen/Qwen2.5-1.5B-Instruct --max-examples 50 --method both

    python run/run_eval.py --input data/ramdocs...test.jsonl \
        --model Qwen/Qwen2.5-1.5B-Instruct --max-examples 50 --method both
"""

from __future__ import annotations

import argparse
import json
import time
from typing import Any, Dict, List

import vitaminc_fever as VF
from ramdocs import HFGenerator


def _read_jsonl(path: str, limit=None) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
            if limit is not None and len(rows) >= limit:
                break
    return rows


def _is_ramdocs(row: Dict[str, Any]) -> bool:
    return str(row.get("dataset", "")).lower().startswith("ramdocs") or "deletable_ids" in row


def run(args) -> None:
    rows = _read_jsonl(args.input, limit=args.max_examples)
    if not rows:
        raise SystemExit("no instances loaded")

    ramdocs_mode = _is_ramdocs(rows[0])
    print(f"loaded {len(rows)} instances  |  mode = {'RAMDocs (id)' if ramdocs_mode else 'VitaminC/FEVER (string)'}")

    gen = HFGenerator.from_pretrained(args.model)
    print("loaded model:", args.model)

    if ramdocs_mode:
        _run_ramdocs(rows, gen, args)
    else:
        _run_string(rows, gen, args)


# --------------------------------------------------------------------------- #
# VitaminC / FEVER (string-matched) path
# --------------------------------------------------------------------------- #
def _run_string(rows, gen, args) -> None:
    import ramdocs  # only for tqdm import convenience
    try:
        from tqdm.auto import tqdm
    except ImportError:
        def tqdm(x, **k): return x

    qxr_scores, direct_scores, calls = [], [], []
    out_rows = []

    for row in tqdm(rows, desc="instances"):
        inst = {
            "id": row.get("id", ""),
            "facts": [str(x) for x in row["facts"]],
            "gold_repairs": row.get("gold_repairs", [[]]),
        }
        rec: Dict[str, Any] = {"id": inst["id"], "dataset": row.get("dataset")}

        if args.method in ("qxr", "both"):
            oracle = VF.VitaminCFeverOracle(gen.generate)
            q = VF.run_qxr_instance(inst, oracle, enable_monotone_cache=args.monotone_cache)
            s = VF.score_instance(inst, q["removed"])
            qxr_scores.append(s)
            calls.append(q["raw_calls"])
            rec.update(qxr_removed=q["removed"], qxr_metrics=s, qxr_calls=q["raw_calls"])

        if args.method in ("direct", "both"):
            d = VF.run_direct_instance(inst, gen.generate)
            s = VF.score_instance(inst, d["removed"])
            direct_scores.append(s)
            rec.update(direct_removed=d["removed"], direct_metrics=s)

        out_rows.append(rec)

    _write(args.output, out_rows)
    print(f"\n== {args.model}  ({len(rows)} instances) ==")
    if direct_scores:
        a = VF.aggregate(direct_scores)
        print(f"  Direct  P={a['precision']:.3f}  R={a['recall']:.3f}  F1={a['f1']:.3f}")
    if qxr_scores:
        a = VF.aggregate(qxr_scores)
        print(f"  QXR     P={a['precision']:.3f}  R={a['recall']:.3f}  F1={a['f1']:.3f}")
        print(f"  avg QXR model calls/instance: {sum(calls)/len(calls):.1f}")


# --------------------------------------------------------------------------- #
# RAMDocs (id-based) path
# --------------------------------------------------------------------------- #
def _run_ramdocs(rows, gen, args) -> None:
    import ramdocs as R
    try:
        from tqdm.auto import tqdm
    except ImportError:
        def tqdm(x, **k): return x

    # Reuse the RAMDocs loader's field normalization.
    instances = R.load_instances(args.input, limit=args.max_examples)

    qxr_counts, direct_counts, calls = [], [], []
    out_rows = []
    for inst in tqdm(instances, desc="instances"):
        rec: Dict[str, Any] = {"id": inst["id"], "dataset": "ramdocs"}
        if args.method in ("qxr", "both"):
            oracle = R.RamdocsTextOracle(gen.generate)
            q = R.run_qxr_instance(inst, oracle, enable_monotone_cache=args.monotone_cache)
            qxr_counts.append(R.instance_counts(inst, q["removed"]))
            calls.append(q["raw_calls"])
            rec.update(qxr_removed=q["removed"], qxr_calls=q["raw_calls"])
        if args.method in ("direct", "both"):
            d = R.run_direct_instance(inst, gen)
            direct_counts.append(R.instance_counts(inst, d["removed"]))
            rec.update(direct_removed=d["removed"])
        out_rows.append(rec)

    _write(args.output, out_rows)
    print(f"\n== {args.model}  ({len(instances)} instances)  [keep-set] ==")
    if direct_counts:
        a = R.aggregate(direct_counts)
        print(f"  Direct  P={a['precision']:.3f} R={a['recall']:.3f} F1={a['f1']:.3f}")
    if qxr_counts:
        a = R.aggregate(qxr_counts)
        print(f"  QXR     P={a['precision']:.3f} R={a['recall']:.3f} F1={a['f1']:.3f}")
        print(f"  avg QXR model calls/instance: {sum(calls)/len(calls):.1f}")


def _write(path, rows) -> None:
    if not path:
        return
    import os
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Headless QXR vs direct evaluation.")
    ap.add_argument("--input", required=True, help="Instance JSONL.")
    ap.add_argument("--model", required=True, help="HF model name (a small instruct model is fine).")
    ap.add_argument("--output", default="", help="Optional JSONL to write per-instance results.")
    ap.add_argument("--max-examples", type=int, default=None)
    ap.add_argument("--method", choices=["qxr", "direct", "both"], default="both")
    ap.add_argument("--monotone-cache", action="store_true",
                    help="Enable monotone-inference cache (fewer calls; default off = closest to paper).")
    return ap


if __name__ == "__main__":
    run(build_parser().parse_args())
