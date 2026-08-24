"""Build VitaminC / FEVER instances from the public datasets.

Downloads the datasets via ``datasets`` and writes the instance schema consumed
by ``run_eval.py``.

    python run/build_datasets.py --dataset vitaminc --num-sets 200 --out data/vitaminc.jsonl
    python run/build_datasets.py --dataset fever    --num-sets 200 --out data/fever.jsonl
"""

from __future__ import annotations

import argparse
import json
import os

import vitaminc_fever as VF


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", required=True, choices=["vitaminc", "fever"])
    ap.add_argument("--out", required=True, help="Output JSONL path.")
    ap.add_argument("--num-sets", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    from datasets import load_dataset

    if args.dataset == "vitaminc":
        ds = load_dataset("tals/vitaminc")["test"]
        insts = VF.build_vitaminc_instances(ds, num_sets=args.num_sets, seed=args.seed)
    else:
        ds = load_dataset("copenlu/fever_gold_evidence")["test"]
        insts = VF.build_fever_instances(ds, num_sets=args.num_sets, seed=args.seed)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for inst in insts:
            f.write(json.dumps(inst, ensure_ascii=False) + "\n")

    n_facts = sum(len(i["facts"]) for i in insts) / max(len(insts), 1)
    print(f"wrote {len(insts)} {args.dataset} instances to {args.out} "
          f"(avg {n_facts:.1f} facts/instance)")


if __name__ == "__main__":
    main()
