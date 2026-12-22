"""
splits.py
---------
Leave-one-circuit-out folds shared by the CNN scripts.

Groups are circuits, not races: 2023 Monaco and 2024 Monaco always land on
the same side of the split.
"""

import numpy as np


def circuit_of(race_id: str) -> str:
    """'2023_Monaco' -> 'Monaco'"""
    return race_id.split("_", 1)[1]


def circuit_folds(circuits):
    """
    Yield (test_circuit, val_circuit, train_idx, val_idx, test_idx), one fold
    per circuit. The validation circuit is used to pick the checkpoint, so
    the test circuit is only ever scored once.
    """
    circuits = np.asarray(circuits)
    names = sorted(set(circuits))
    if len(names) < 3:
        raise ValueError(f"Need at least 3 circuits for train/val/test, got {len(names)}")

    for i, test in enumerate(names):
        val = names[(i + 1) % len(names)]
        yield (
            test,
            val,
            np.where((circuits != test) & (circuits != val))[0],
            np.where(circuits == val)[0],
            np.where(circuits == test)[0],
        )
