"""
corners.py
----------
Which corners give a driver away? Finds the corners of each circuit from the
speed trace, describes how each lap takes them, and scores each corner on its
own: train on one season, identify the driver in the other.

Usage:
    python src/features/corners.py
"""

import os

import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score

from engineer import load_config, load_driver_data

GRID = 1000               # points per lap, evenly spaced in distance
WINDOW_M = 150            # metres either side of the apex
MIN_SPEED_DROP = 25       # km/h, smaller dips are not counted as corners
CHANNELS = ["Speed", "Throttle", "Brake", "nGear"]


def lap_by_distance(lap: pd.DataFrame, seconds: np.ndarray):
    """Returns (channels on an even distance grid, lap length in metres)."""
    speed = lap["Speed"].values.astype(float)
    step = np.diff(seconds, prepend=seconds[0]) * speed / 3.6
    dist = np.cumsum(step)
    length = dist[-1]
    grid = np.linspace(0, length, GRID)
    return {c: np.interp(grid, dist, lap[c].values.astype(float)) for c in CHANNELS}, length


def find_corners(speed: np.ndarray, length: float) -> np.ndarray:
    """Grid indices of the speed minima on a circuit's median lap."""
    apexes, _ = find_peaks(-speed, prominence=MIN_SPEED_DROP,
                           distance=max(1, int(60 / length * GRID)))
    return apexes


def corner_features(lap: dict, apex: int, length: float) -> dict:
    metres = length / GRID
    half = int(WINDOW_M / metres)
    lo, hi = max(0, apex - half), min(GRID, apex + half)
    speed, throttle, brake, gear = (lap[c][lo:hi] for c in CHANNELS)
    slowest = int(speed.argmin())
    braking = np.flatnonzero(brake[:slowest + 1] > 0.5)
    on_power = np.flatnonzero(throttle[slowest:] >= 95)
    return {
        "min_speed": speed[slowest],
        "apex_offset": (lo + slowest - apex) * metres,
        "entry_speed": speed[0],
        "exit_speed": speed[-1],
        "brake_point": (slowest - braking[0]) * metres if len(braking) else 0.0,
        "brake_share": brake.mean(),
        "full_throttle_after": on_power[0] * metres if len(on_power) else WINDOW_M,
        "mean_throttle": throttle.mean(),
        "min_gear": gear.min(),
        "overlap": ((throttle > 10) & (brake > 0.5)).mean(),
    }


def circuit_table(df: pd.DataFrame):
    """
    Returns one row per lap and corner for all seasons of one circuit, and the
    circuit's median speed trace.
    """
    laps = []
    for (season, driver, number), lap in df.groupby(["Season", "Driver", "LapNumber"]):
        seconds = lap["SessionTime"].dt.total_seconds().values
        if len(lap) >= 50:
            laps.append((season, driver, number, *lap_by_distance(lap, seconds)))

    length = float(np.median([l[4] for l in laps]))
    median_speed = np.median([l[3]["Speed"] for l in laps], axis=0)
    rows = []
    for number, apex in enumerate(find_corners(median_speed, length), 1):
        for season, driver, lap_number, lap, _ in laps:
            rows.append({"Season": season, "Driver": driver, "LapNumber": lap_number,
                         "corner": number, "apex_m": round(apex / GRID * length),
                         **corner_features(lap, apex, length)})
    trace = pd.DataFrame({"distance_m": np.linspace(0, length, GRID).round(1),
                          "speed": median_speed.round(1)})
    return pd.DataFrame(rows), trace


def score(table: pd.DataFrame, drivers: list, seed: int) -> pd.DataFrame:
    """Balanced accuracy per corner, averaged over both season directions."""
    meta = ["Season", "Driver", "LapNumber", "corner", "apex_m"]
    features = [c for c in table.columns if c not in meta]
    rows = []
    for (corner, apex_m), sub in table.groupby(["corner", "apex_m"]):
        accs, recalls = [], []
        for season in sorted(sub["Season"].unique()):
            train, test = sub[sub["Season"] != season], sub[sub["Season"] == season]
            model = RandomForestClassifier(300, min_samples_leaf=3, random_state=seed, n_jobs=4)
            pred = model.fit(train[features], train["Driver"]).predict(test[features])
            accs.append(balanced_accuracy_score(test["Driver"], pred))
            recalls.append((pred == test["Driver"]).groupby(test["Driver"]).mean())
        recall = pd.concat(recalls, axis=1).mean(axis=1)
        rows.append({"corner": corner, "apex_m": apex_m,
                     "median_min_speed": sub["min_speed"].median(),
                     "accuracy": np.mean(accs), **{d: recall[d] for d in drivers}})
    return pd.DataFrame(rows)


def main():
    cfg = load_config()
    seasons_by_race = {}
    for race in cfg["races"]:
        seasons_by_race.setdefault(race["race"], []).append(race["year"])

    results, traces = [], []
    for race, seasons in seasons_by_race.items():
        df = pd.concat([load_driver_data(cfg["data"]["processed_dir"], f"{y}_{race.lower()}",
                                         cfg["drivers"]) for y in seasons])
        table, trace = circuit_table(df)
        traces.append(trace.assign(circuit=race))
        scores = score(table, cfg["drivers"], cfg["model"]["random_seed"])
        scores.insert(0, "circuit", race)
        results.append(scores)
        print(scores.round(2).to_string(index=False), flush=True)

    features_dir = cfg["data"]["features_dir"]
    pd.concat(results).round(4).to_csv(os.path.join(features_dir, "corner_scores.csv"), index=False)
    pd.concat(traces).to_csv(os.path.join(features_dir, "corner_speed_traces.csv"), index=False)


if __name__ == "__main__":
    main()
