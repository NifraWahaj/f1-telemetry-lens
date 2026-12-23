import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "features"))

import engineer


def make_lap(throttle, brake=0, speed=200.0, gear=6):
    n = len(throttle)
    return pd.DataFrame({
        "Throttle": np.asarray(throttle, dtype=float),
        "Brake": np.broadcast_to(brake, n),
        "Speed": np.broadcast_to(speed, n).astype(float),
        "nGear": np.broadcast_to(gear, n),
    })


def test_ratios():
    lap = make_lap([100, 100, 0, 50], brake=[0, 0, 0, 1])
    assert engineer.full_throttle_ratio(lap) == 0.5
    assert engineer.brake_duration_ratio(lap) == 0.25
    assert engineer.coasting_ratio(lap) == 0.25
    assert engineer.throttle_brake_overlap(lap) == 0.25


def test_throttle_smoothness():
    assert engineer.throttle_smoothness(make_lap([0, 10, 0, 10])) == 10


def test_gear_changes_per_100_samples():
    assert engineer.gear_change_frequency(make_lap([100] * 4, gear=[3, 4, 4, 5])) == 50


def test_speed_at_throttle_lift():
    lap = make_lap([100, 0, 100, 50, 0], speed=[300, 290, 200, 180, 160])
    assert engineer.speed_at_throttle_lift(lap) == 290
    assert np.isnan(engineer.speed_at_throttle_lift(make_lap([100] * 5)))


def test_mean_corner_speed_uses_low_gears_only():
    assert engineer.mean_corner_speed(make_lap([50] * 3, speed=[80, 120, 300], gear=[2, 4, 8])) == 100
    assert np.isnan(engineer.mean_corner_speed(make_lap([100] * 3, gear=8)))


def lap_table(n_samples):
    lap = make_lap([100, 0] * (n_samples // 2))
    return lap.assign(Driver="VER", Race="Monza", Season=2023, LapNumber=5.0, LapTime_s=85.0)


def test_extract_lap_features_skips_short_laps():
    laps = pd.concat([lap_table(100), lap_table(20).assign(LapNumber=6.0)])
    out = engineer.extract_lap_features(laps)
    assert out["LapNumber"].tolist() == [5.0]
    assert set(engineer.FEATURE_FUNCTIONS) <= set(out.columns)


def test_same_lap_number_in_two_seasons_stays_separate():
    laps = pd.concat([lap_table(100), lap_table(100).assign(Season=2024)])
    assert engineer.extract_lap_features(laps)["Season"].tolist() == [2023, 2024]


def test_failing_feature_becomes_nan(monkeypatch):
    def broken(lap):
        raise ValueError("boom")

    monkeypatch.setitem(engineer.FEATURE_FUNCTIONS, "speed_variance", broken)
    out = engineer.extract_lap_features(lap_table(100))
    assert np.isnan(out["speed_variance"].iloc[0])
