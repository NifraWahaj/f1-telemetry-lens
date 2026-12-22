import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "models"))

from cnn_encoder import resample
from splits import circuit_folds, circuit_of

RACES = [f"{y}_{c}" for y in (2023, 2024) for c in ("Monaco", "Monza", "Suzuka", "Bahrain")]


def test_circuit_never_shared_between_train_val_and_test():
    circuits = np.array([circuit_of(r) for r in RACES])
    tested = []
    for test, val, train_idx, val_idx, test_idx in circuit_folds(circuits):
        groups = [set(circuits[i]) for i in (train_idx, val_idx, test_idx)]
        assert groups[1] == {val} and groups[2] == {test}
        assert not (groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])
        assert len(train_idx) + len(val_idx) + len(test_idx) == len(circuits)
        tested.extend(test_idx)
    assert sorted(tested) == list(range(len(circuits)))


def test_too_few_circuits():
    with pytest.raises(ValueError):
        list(circuit_folds(["Monaco", "Monza"]))


@pytest.mark.parametrize("n", [560, 750, 804])
def test_resample_covers_whole_lap(n):
    lap = np.arange(n, dtype=np.float32)
    out = resample(lap, 750)
    assert len(out) == 750
    assert out[0] == 0 and out[-1] == n - 1


def test_resample_keeps_discrete_values():
    gears = np.array([1, 2, 5, 8] * 150, dtype=np.float32)
    assert set(resample(gears, 750, discrete=True)) == {1, 2, 5, 8}
