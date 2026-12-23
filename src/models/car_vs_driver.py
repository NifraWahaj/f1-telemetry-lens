"""
car_vs_driver.py
----------------
Is the CNN recognising the driver or the car? Two tests on the OpenF1 data
(run src/data/fetch_openf1.py first). Test circuits are always unseen.

pairs: tell two teammates apart, 2023-24. Same car, so 50% means the model
       only knows the car.
grid:  train on ten drivers from 2023-24, then test on 2023-24 and on 2025,
       when Hamilton and Sainz had changed teams.

Usage:
    python src/models/car_vs_driver.py pairs
    python src/models/car_vs_driver.py grid
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
from xgboost import XGBClassifier

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "features"))

from cnn_encoder import (
    build_sequences, fit, get_device, lap_metadata, load_config, load_raw_telemetry,
    predict, SEQ_LEN, TELEMETRY_CHANNELS,
)
from engineer import FEATURE_FUNCTIONS, extract_lap_features
from splits import circuit_folds, circuit_of

SEEDS = [0, 1, 2]


def load(cfg, seasons, drivers) -> pd.DataFrame:
    races = [{"year": y, "race": r} for y in seasons for r in cfg["openf1"]["circuits"]]
    return load_raw_telemetry(cfg["openf1"]["dir"], races, drivers)


def flatten_throttle(sequences: np.ndarray) -> np.ndarray:
    """
    Some cars log full throttle as 99 and others as 100. Snap both ends of the
    pedal so that this cannot identify anyone.
    """
    out = sequences.copy()
    i = TELEMETRY_CHANNELS.index("Throttle")
    throttle = out[:, i]
    top = 100 / 104
    out[:, i] = np.where(throttle >= 0.95 * top, top, np.where(throttle <= 0.1 * top, 0, throttle))
    return out


def held_out_predictions(sequences, labels, circuits, trainable, dim, device, seed):
    """
    Predict every lap with a model that never saw its circuit. Only laps
    marked trainable are used for training and checkpoint selection.
    """
    torch.manual_seed(seed)
    n_classes = labels.max() + 1
    pred = np.empty(len(labels), dtype=int)
    for _, _, train_idx, val_idx, test_idx in circuit_folds(circuits):
        model, _, _ = fit(sequences, labels, train_idx[trainable[train_idx]],
                          val_idx[trainable[val_idx]], n_classes, dim, device)
        pred[test_idx] = predict(model, sequences[test_idx], device)[1].argmax(1)
    return pred


def run_pairs(cfg, device):
    dim = cfg["model"]["embedding_dim"]
    rows = []
    for pair in cfg["teammates"]:
        df = load(cfg, [2023, 2024], pair)
        name = "/".join(pair)

        feats = extract_lap_features(df)
        y = (feats["Driver"] == pair[1]).astype(int)
        xgb = XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05,
                            subsample=0.8, colsample_bytree=0.8, random_state=0)
        pred = cross_val_predict(xgb, feats[list(FEATURE_FUNCTIONS)], y,
                                 groups=feats["Race"], cv=LeaveOneGroupOut())
        rows.append({"pair": name, "model": "xgboost", "seed": 0, "n_laps": len(y),
                     "balanced_acc": balanced_accuracy_score(y, pred)})

        sequences, drivers, meta = build_sequences(df, SEQ_LEN)
        labels = (np.array(drivers) == pair[1]).astype(int)
        circuits = lap_metadata(meta)["Race"].map(circuit_of).values
        everything = np.ones(len(labels), dtype=bool)
        runs = [("cnn", sequences, s) for s in SEEDS]
        runs.append(("cnn_flat_throttle", flatten_throttle(sequences), SEEDS[0]))
        for model, x, seed in runs:
            pred = held_out_predictions(x, labels, circuits, everything, dim, device, seed)
            rows.append({"pair": name, "model": model, "seed": seed, "n_laps": len(labels),
                         "balanced_acc": balanced_accuracy_score(labels, pred)})
            print(rows[-1], flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(cfg["data"]["features_dir"], "teammate_pairs.csv"), index=False)
    print(out.groupby(["pair", "model"])["balanced_acc"].agg(["mean", "min", "max"]).round(3))


def run_grid(cfg, device):
    dim = cfg["model"]["embedding_dim"]
    df = load(cfg, cfg["openf1"]["seasons"], list(cfg["openf1"]["drivers"]))
    sequences, drivers, lap_meta = build_sequences(df, SEQ_LEN)
    meta = lap_metadata(lap_meta)
    meta["Season"] = meta["Race"].str[:4].astype(int)
    meta["Race"] = meta["Race"].map(circuit_of)

    names, labels = np.unique(drivers, return_inverse=True)
    trainable = (meta["Season"] < 2025).values
    for seed in SEEDS:
        pred = held_out_predictions(sequences, labels, meta["Race"].values,
                                    trainable, dim, device, seed)
        meta[f"pred_{seed}"] = names[pred]
        hit = pred == labels
        print(f"seed {seed}: 2023-24 {hit[trainable].mean():.3f}  2025 {hit[~trainable].mean():.3f}",
              flush=True)
    meta.to_csv(os.path.join(cfg["data"]["features_dir"], "grid_predictions.csv"), index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("test", choices=["pairs", "grid"])
    args = parser.parse_args()
    {"pairs": run_pairs, "grid": run_grid}[args.test](load_config(), get_device())
