"""
fetch_openf1.py
---------------
Downloads race telemetry from the OpenF1 API (https://openf1.org) for the
teammate and team-change studies. No account is needed.

Writes data/openf1/<season>_<race>/<driver>.parquet with the same columns as
fetch_telemetry.py. Existing files are skipped, so it can be re-run after an
interruption.

Usage:
    python src/data/fetch_openf1.py
"""

import os
import time

import numpy as np
import pandas as pd
import requests

from fetch_telemetry import load_config, save_parquet

API = "https://api.openf1.org/v1"
REQUEST_GAP_S = 2.1        # free tier allows 30 requests per minute
SAMPLE_RATE_HZ = 5
MIN_RAW_RATE_HZ = 2.5      # drop laps with large holes in the feed
QUICKLAP_THRESHOLD = 1.07


def get(endpoint: str, **params) -> pd.DataFrame:
    for attempt in range(6):
        time.sleep(REQUEST_GAP_S * 2 ** attempt)
        try:
            response = requests.get(f"{API}/{endpoint}", params=params, timeout=120)
        except requests.RequestException as e:
            print(f"  [retry] {endpoint}: {e}")
            continue
        if response.status_code == 404:  # OpenF1 answers 404 for "no rows"
            return pd.DataFrame()
        if response.ok:
            return pd.DataFrame(response.json())
        print(f"  [retry] {endpoint}: HTTP {response.status_code}")
    raise RuntimeError(f"OpenF1 request failed: {endpoint} {params}")


def quick_laps(laps: pd.DataFrame) -> pd.DataFrame:
    """Timed laps within 107% of the driver's best, without out-laps."""
    laps = laps.dropna(subset=["lap_duration", "date_start"])
    laps = laps[~laps["is_pit_out_lap"].astype(bool)]
    return laps[laps["lap_duration"] < laps["lap_duration"].min() * QUICKLAP_THRESHOLD]


def slice_lap(car: pd.DataFrame, start: pd.Timestamp, duration: float):
    """
    Cut one lap out of the car data and put it on an even time grid. The feed
    is irregular, and the pattern of gaps should not end up in the features.
    """
    t = (car["date"] - start).dt.total_seconds().values
    lap = car[(t >= -0.5) & (t <= duration + 0.5)]
    t = t[(t >= -0.5) & (t <= duration + 0.5)]
    if len(lap) < duration * MIN_RAW_RATE_HZ:
        return None

    grid = np.arange(0, duration, 1 / SAMPLE_RATE_HZ)
    nearest = np.abs(t[:, None] - grid[None, :]).argmin(axis=0)
    return pd.DataFrame({
        "Brake": (lap["brake"].values[nearest] > 0).astype(int),
        "Throttle": np.interp(grid, t, lap["throttle"].clip(0, 100)),
        "Speed": np.interp(grid, t, lap["speed"]),
        "nGear": lap["n_gear"].values[nearest],
        "RPM": np.interp(grid, t, lap["rpm"]),
        "Time_s": grid,
    })


def fetch_driver(session_key: int, number: int, laps: pd.DataFrame) -> pd.DataFrame:
    laps = quick_laps(laps[laps["driver_number"] == number])
    if laps.empty:
        return pd.DataFrame()
    car = get("car_data", session_key=session_key, driver_number=number)
    if car.empty:
        return pd.DataFrame()
    car["date"] = pd.to_datetime(car["date"], format="ISO8601")
    car = car.sort_values("date")

    out = []
    for lap in laps.itertuples():
        start = pd.to_datetime(lap.date_start)
        tel = slice_lap(car, start, lap.lap_duration)
        if tel is not None:
            out.append(tel.assign(LapNumber=lap.lap_number, LapTime_s=lap.lap_duration))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def main():
    cfg = load_config()["openf1"]
    numbers = {**cfg["drivers"], **cfg["more_drivers"]}
    for season in cfg["seasons"]:
        sessions = get("sessions", year=season, session_name="Race").set_index("circuit_short_name")
        for race, circuit in cfg["circuits"].items():
            session_key = int(sessions.loc[circuit, "session_key"])
            tag = f"{season}_{race.lower()}"
            paths = {d: os.path.join(cfg["dir"], tag, f"{d}.parquet") for d in numbers}
            missing = [d for d, p in paths.items() if not os.path.exists(p)]
            if not missing:
                continue

            print(f"[race] {tag}", flush=True)
            laps = get("laps", session_key=session_key)
            for driver in missing:
                df = fetch_driver(session_key, numbers[driver], laps)
                if df.empty:
                    print(f"  [skip] {driver}: no usable laps")
                    continue
                save_parquet(df.assign(Driver=driver, Race=race, Season=season), paths[driver])


if __name__ == "__main__":
    main()
