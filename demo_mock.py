"""Run QXR end-to-end with the mock oracle (no model, no API keys, no GPU).

    python examples/demo_mock.py
"""

from qxr import FactStore, MonotoneOracleCache, qxr_global
from qxr.oracle import MockHiddenConflictOracle


def main() -> None:
    facts = [
        "The keynote started before the panel discussion.",
        "The panel discussion started before the networking session.",
        "The networking session started before the keynote.",
        "The keynote was held in Hall A.",
        "Poster demos happened during networking.",
    ]

    store = FactStore.from_facts(facts)

    # The hidden conflict is the temporal cycle among facts 0, 1, 2.
    base_oracle = MockHiddenConflictOracle(hidden_conflicts=[[0, 1, 2]])
    oracle = MonotoneOracleCache(base_oracle)

    result = qxr_global(store.ids(), oracle, validate_conflicts=True)

    print("Removed:", result.removed_facts(store))
    print("Kept:   ", result.repaired_facts(store))
    print("Converged:", result.converged)
    print("Oracle stats:", oracle.stats())


if __name__ == "__main__":
    main()
