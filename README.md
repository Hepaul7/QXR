# QXR — Global Consistency Repair for Natural-Language Claim Sets

Code for **QXR (Query-eXplain-and-Repair)**, from *Global Consistency Repair for
Natural-Language Claim Sets*, to appear at EMNLP 2026.

Given an inconsistent set of natural-language claims, QXR preserves the largest
jointly coherent subset while localizing the compact sources of inconsistency.
It treats an LLM as a noisy set-level consistency oracle, localizes minimal
unsatisfiable subsets (MUSes) with QuickXplain, and repairs the set by deleting a
small greedy hitting set of claims — rather than discarding every claim involved
in any conflict, as direct all-at-once judging tends to.

Preprint (Short, Early Version): https://arxiv.org/abs/2601.13600. Any open-weight instruct model (via
Transformers) or your own oracle can serve as the judge.

Full paper coming soon... 

## Install

```bash
# Core library (algorithm + mock oracle + metrics) — no heavy dependencies:
pip install -e .

# With the open-weight Hugging Face backend (torch + transformers):
pip install -e ".[hf]"

# Everything (HF backend + CLI runner):
pip install -e ".[all]"
```

The core is dependency-free, so the algorithm and the full test suite run
without a GPU or any model download.

## Quickstart (no model needed)

```python
from qxr import FactStore, MonotoneOracleCache, qxr_global
from qxr.oracle import MockHiddenConflictOracle

facts = [
    "The keynote started before the panel.",
    "The panel started before the networking session.",
    "The networking session started before the keynote.",   # closes a cycle
    "The keynote was in Hall A.",
]
store = FactStore.from_facts(facts)

# A mock oracle with a hidden 3-cycle among facts 0,1,2 (stands in for an LLM).
oracle = MonotoneOracleCache(MockHiddenConflictOracle([[0, 1, 2]]))

result = qxr_global(store.ids(), oracle)
print(result.removed_facts(store))    # one claim deleted to break the cycle
print(result.repaired_facts(store))   # everything else preserved
```

Run the bundled demo:

```bash
python examples/demo_mock.py
```

## Using an open-weight model

```python
from qxr import FactStore, MonotoneOracleCache, qxr_global
from qxr.hf import HuggingFaceConsistencyOracle
from qxr.oracle import make_id_oracle_from_text_oracle

store = FactStore.from_facts(my_claims)

text_oracle = HuggingFaceConsistencyOracle.from_pretrained(
    "Qwen/Qwen2.5-7B-Instruct"      # any instruct model on the Hub
)
id_oracle = MonotoneOracleCache(
    make_id_oracle_from_text_oracle(store, text_oracle)
)

result = qxr_global(store.ids(), id_oracle)
print(result.summary(store))
print("model calls:", id_oracle.raw_calls, "cache hits:", id_oracle.cache_hits)
```

The oracle is **pluggable**: anything callable as `oracle(facts, context) ->
bool` (returning `True` iff inconsistent) works. Swap in a different provider,
an ensemble, or a rule-based checker without touching the algorithm.

## Command-line experiment runner

```bash
pip install -e ".[all]"

qxr-run \
  --input  data/instances.jsonl \
  --output results/qwen7b.jsonl \
  --model  Qwen/Qwen2.5-7B-Instruct \
  --max-examples 20
```

Each input row is `{"id", "facts": [...], "gold_remove": [...], optional
"scopes", optional "context"}`. Each output row records the repaired/removed
sets, keep-set precision-recall-F1 against the gold annotations, and the
**empirical oracle call counts** (real model calls vs. cache hits).

## How it works

| Step | Function | What it does |
|------|----------|--------------|
| Diagnose | `qx_mus` | QuickXplain localizes a subset-minimal conflict (MUS) in `O(k log n)` oracle calls |
| Repair | `greedy_hitting_set` | Deletes a small set hitting every discovered MUS (`1 + ln m` approximation) |
| Loop | `qxr` / `qxr_global` | Alternates diagnose→repair over scopes until every scope is consistent |
| Cache | `MonotoneOracleCache` | Uses monotonicity to skip and count redundant oracle calls |

The default setting is the fully global scope `C = {F}` (`qxr_global`); pass
`scopes=[[...], ...]` for scoped repair.

## Package layout

```
src/qxr/
  core.py       # FactStore, qx_mus, greedy_hitting_set, qxr, qxr_global
  oracle.py     # oracle protocol, prompt/parse, MonotoneOracleCache, mock oracle
  hf.py         # HuggingFaceConsistencyOracle (optional torch/transformers)
  baselines.py  # direct all-at-once baseline
  metrics.py    # keep-set precision, recall, F1
  data.py       # JSONL instance I/O
  cli.py        # `qxr-run` experiment runner
run/            # dataset builders + runners for RAMDocs, VitaminC, FEVER
tests/          # core-correctness tests (mock oracle; no GPU)
examples/       # runnable demo
```

## Tests

```bash
pip install -e ".[dev]"
pytest
```

The suite covers QuickXplain minimality, hitting-set coverage, repair-loop
convergence and preservation, the monotone cache, response parsing, and
metrics — all with the deterministic mock oracle, so no model is required.

## Running the experiments

The `run/` directory runs QXR and the direct baseline on the three benchmarks
with an open-weight model, using the exact prompts from the experiments. Data is
not bundled; check each dataset's terms and supply your own copy.

### VitaminC / FEVER (headless)

```bash
pip install -e ".[all]"
cd run

# 1. Build instances from the public datasets (needs internet once):
python build_datasets.py --dataset vitaminc --num-sets 200 --out data/vitaminc.jsonl
python build_datasets.py --dataset fever    --num-sets 200 --out data/fever.jsonl

# 2. Run QXR vs. the direct baseline with a small model:
python run_eval.py --input data/vitaminc.jsonl \
    --model Qwen/Qwen2.5-1.5B-Instruct --max-examples 50 --method both
python run_eval.py --input data/fever.jsonl \
    --model Qwen/Qwen2.5-1.5B-Instruct --max-examples 50 --method both
```

`run_eval.py` prints QXR and direct precision/recall/F1 and the average model
calls per instance. It auto-detects RAMDocs vs. VitaminC/FEVER instances, so the
same runner covers all three benchmarks.

### RAMDocs (notebook)

`run/run_ramdocs.ipynb` runs QXR and the direct baseline on RAMDocs with the
protected-fact repair path. Set `MODEL_NAME` (`Qwen/Qwen2.5-7B-Instruct` by
default; `-1.5B` for small GPUs) and point `DATA_PATH` at your RAMDocs JSONL. Its
final cell is a no-model check (a perfect oracle built from the gold conflicts)
that needs no GPU or download.

The `run/` harnesses and metrics are regression-tested against a perfect oracle
in `tests/test_run.py` (no model, no downloads).

## Citation

```bibtex
@inproceedings{he2026qxr,
  title     = {Global Consistency Repair for Natural-Language Claim Sets},
  author    = {He, Paul and Kirschbaum, Elke and Kasiviswanathan, Shiva},
  booktitle = {Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing (EMNLP)},
  year      = {2026},
  note      = {arXiv:2601.13600},
}
```

## License

MIT — see [LICENSE](LICENSE).
