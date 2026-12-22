import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))

from lap_upload import LapError, load_encoder, match_lap, read_lap

DRIVERS = ["ALO", "HAM", "LEC", "NOR", "SAI", "VER"]


def make_csv(n=400, **columns):
    base = {"Speed": np.linspace(80, 320, n), "Throttle": 50.0, "Brake": 0.0, "Gear": 5}
    return pd.DataFrame({**base, **columns}, index=range(n))


def test_units_and_aliases():
    df = make_csv().rename(columns={"Speed": "Ground Speed (mph)", "Gear": "nGear"})
    df["Ground Speed (mph)"] /= 1.609344
    df["Throttle"], df["Brake"] = 0.5, 0.2
    lap = read_lap(df, "mph")
    assert lap["Speed"].max() == pytest.approx(320)
    assert (lap["Throttle"] == 50).all() and (lap["Brake"] == 1).all()


def test_uneven_time_is_resampled():
    t = np.concatenate([np.linspace(0, 10, 300, endpoint=False), np.linspace(10, 80, 100)])
    lap = read_lap(make_csv(Time=t, Speed=100 + t))
    assert np.allclose(np.diff(lap["Speed"]), np.diff(lap["Speed"])[0])


def test_picks_one_lap():
    df = make_csv(Lap=np.repeat([1, 2], 200))
    assert len(read_lap(df, lap_number=2)) == 200


@pytest.mark.parametrize("df, message", [
    (make_csv().drop(columns="Gear"), "Missing column: Gear"),
    (make_csv(n=20), "Only 20 usable rows"),
    (make_csv(Speed=900.0), "Check the speed unit"),
    (make_csv(Time=np.linspace(80, 0, 400)), "time column"),
])
def test_bad_files(df, message):
    with pytest.raises(LapError, match=message):
        read_lap(df)


def test_real_lap_matches_its_driver():
    model = load_encoder(ROOT / "outputs/models/all_races_cnn_encoder.pt", len(DRIVERS), 32)
    embeddings = pd.read_csv(ROOT / "data/features/all_races_embeddings.csv")
    laps = pd.read_parquet(ROOT / "data/processed/2024_suzuka/HAM.parquet")
    lap = laps[laps["LapNumber"] == laps["LapNumber"].iloc[0]]
    probs, closeness = match_lap(read_lap(lap[["Speed", "Throttle", "Brake", "nGear"]]),
                                 model, embeddings, DRIVERS)
    assert max(probs, key=probs.get) == "HAM"
    assert closeness > 0.2

    noise = read_lap(make_csv(n=750, Speed=np.random.default_rng(0).uniform(50, 300, 750)))
    assert match_lap(noise, model, embeddings, DRIVERS)[1] < 0.05
