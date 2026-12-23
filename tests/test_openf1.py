import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "data"))

from fetch_openf1 import quick_laps, slice_lap

START = pd.Timestamp("2024-05-26T14:00:00Z")


def car_data(times):
    return pd.DataFrame({
        "date": START + pd.to_timedelta(times, unit="s"), "speed": 100 + np.asarray(times),
        "throttle": 104, "brake": 100, "n_gear": 5, "rpm": 11000,
    })


def test_slice_lap_uses_even_time_grid():
    times = np.sort(np.random.default_rng(0).uniform(-5, 95, 400))
    lap = slice_lap(car_data(times), START, 80.0)
    assert len(lap) == 400
    assert np.allclose(lap["Speed"][10:-10], 100 + lap["Time_s"][10:-10], atol=0.01)
    assert lap["Throttle"].max() == 100 and set(lap["Brake"]) == {1}


def test_slice_lap_rejects_sparse_data():
    assert slice_lap(car_data(np.arange(0, 80, 1.0)), START, 80.0) is None


def test_quick_laps_drops_slow_out_and_untimed_laps():
    laps = pd.DataFrame({
        "lap_number": [1, 2, 3, 4, 5], "lap_duration": [80.0, 81.0, 95.0, 80.5, None],
        "date_start": ["2024-05-26T14:00:00Z"] * 5, "is_pit_out_lap": [False, False, False, True, False],
    })
    assert quick_laps(laps)["lap_number"].tolist() == [1, 2]
