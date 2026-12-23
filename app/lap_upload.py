"""
Turns an uploaded telemetry CSV into one lap the CNN can read, and finds the
driver it looks most like.
"""

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "models"))

from cnn_encoder import DriverEncoder, SEQ_LEN, TELEMETRY_CHANNELS, lap_to_array

ALIASES = {
    "Speed": {"speed", "speedkmh", "speedkph", "speedmph", "groundspeed", "carspeed"},
    "Throttle": {"throttle", "throttlepos", "throttleposition", "gas", "accelerator"},
    "Brake": {"brake", "brakepos", "brakeposition", "brakepedal"},
    "nGear": {"gear", "ngear", "currentgear"},
    "Time": {"time", "times", "laptime", "currentlaptime", "sessiontime", "elapsedtime"},
    "Lap": {"lap", "lapnumber", "currentlap", "currentlapnum"},
}
SPEED_TO_KMH = {"km/h": 1.0, "mph": 1.609344, "m/s": 3.6}
MIN_SAMPLES = 150


class LapError(ValueError):
    """The file can't be used; the message is shown to the user."""


def rename_columns(df: pd.DataFrame) -> pd.DataFrame:
    names = {}
    for col in df.columns:
        key = re.sub(r"\(.*?\)|\[.*?\]", "", str(col).lower())
        key = re.sub(r"[^a-z]", "", key)
        for target, aliases in ALIASES.items():
            if key in aliases and target not in names.values():
                names[col] = target
    missing = [c for c in TELEMETRY_CHANNELS if c not in names.values()]
    if missing:
        labels = {"nGear": "Gear"}
        raise LapError("Missing column: " + ", ".join(labels.get(m, m) for m in missing))
    return df[list(names)].rename(columns=names)


def pedal_percent(values: pd.Series) -> pd.Series:
    """Accepts 0-1 or 0-100."""
    return (values * 100 if values.max() <= 1.0 else values).clip(0, 100)


def even_time_steps(lap: pd.DataFrame) -> pd.DataFrame:
    """The CNN was trained on laps sampled evenly in time."""
    t = lap["Time"].values
    if np.any(np.diff(t) < 0) or t[-1] <= t[0]:
        raise LapError("The time column has to increase through the lap.")
    grid = np.linspace(t[0], t[-1], SEQ_LEN)
    nearest = np.searchsorted((t[1:] + t[:-1]) / 2, grid)
    out = pd.DataFrame({c: np.interp(grid, t, lap[c]) for c in ("Speed", "Throttle")})
    for c in ("Brake", "nGear"):
        out[c] = lap[c].values[nearest]
    return out


def read_lap(df: pd.DataFrame, speed_unit: str = "km/h", lap_number=None) -> pd.DataFrame:
    df = rename_columns(df).apply(pd.to_numeric, errors="coerce").dropna()
    if lap_number is not None and "Lap" in df.columns:
        df = df[df["Lap"] == lap_number]
    if len(df) < MIN_SAMPLES:
        raise LapError(f"Only {len(df)} usable rows. A lap needs at least {MIN_SAMPLES}.")

    lap = pd.DataFrame({
        "Speed": df["Speed"] * SPEED_TO_KMH[speed_unit],
        "Throttle": pedal_percent(df["Throttle"]),
        "Brake": (pedal_percent(df["Brake"]) > 5).astype(int),
        "nGear": df["nGear"].round().clip(1, 8),
    })
    if lap["Speed"].max() > 400 or lap["Speed"].max() < 100:
        raise LapError(f"Top speed comes out at {lap['Speed'].max():.0f} km/h. Check the speed unit.")
    if "Time" in df.columns:
        lap = even_time_steps(lap.assign(Time=df["Time"]))
    return lap.reset_index(drop=True)


def load_encoder(path, n_classes: int, embedding_dim: int) -> DriverEncoder:
    model = DriverEncoder(len(TELEMETRY_CHANNELS), SEQ_LEN, embedding_dim, n_classes)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()


def match_lap(lap: pd.DataFrame, model: DriverEncoder, embed_df: pd.DataFrame, classes: list):
    """
    Returns (probability per driver, closeness). Closeness is the share of
    real laps that sit further from their nearest neighbour than this lap
    does: near 0 means the lap looks like nothing in the training data.
    """
    x = torch.from_numpy(lap_to_array(lap))[None]
    embedding = model.get_embedding(x)
    with torch.no_grad():
        probs = model.classifier(embedding).softmax(1)[0].numpy()

    real = embed_df[[c for c in embed_df.columns if c.startswith("dim_")]].values
    distance = np.linalg.norm(real - embedding.numpy(), axis=1).min()
    sample = real[::10]
    gaps = np.linalg.norm(sample[:, None] - real[None], axis=2)
    gaps = np.partition(gaps, 1, axis=1)[:, 1]  # 0 is the lap itself
    return dict(zip(classes, probs.astype(float))), float((gaps >= distance).mean())
