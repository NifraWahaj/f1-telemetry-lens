"""
pretrain_results.py
-------------------
Scores the runs saved by pretrain.py, with 95% confidence intervals from
resampling driver-race groups and seeds.

Usage:
    python src/models/pretrain_results.py
"""

import glob
import os

import numpy as np
import pandas as pd

from car_removal_results import bootstrap
from cnn_encoder import load_config


def main():
    cfg = load_config()
    files = sorted(glob.glob(os.path.join(cfg["openf1"]["dir"], "pretrain", "*.parquet")))
    runs = pd.concat([pd.read_parquet(f) for f in files])
    runs["group"] = runs["Driver"] + runs["Season"].astype(str) + runs["Race"]
    runs["hit"] = runs["pred"] == runs["Driver"]

    rng = np.random.default_rng(0)
    rows = []
    for laps, t in runs.groupby("laps_per_race"):
        table = t.groupby(["model", "seed", "group"])["hit"].agg(["sum", "size"]).reset_index()
        boot = bootstrap(table.rename(columns={"model": "method"}), rng)
        by_seed = t.groupby(["model", "seed"])["hit"].mean()
        for model, draws in boot.items():
            diff = draws - boot["transformer"]
            rows.append({"laps_per_race": laps or "all", "model": model, "score": by_seed[model].mean(),
                         "low": np.percentile(draws, 2.5), "high": np.percentile(draws, 97.5),
                         "seed_min": by_seed[model].min(), "seed_max": by_seed[model].max(),
                         "vs_scratch": by_seed[model].mean() - by_seed["transformer"].mean(),
                         "vs_low": np.percentile(diff, 2.5), "vs_high": np.percentile(diff, 97.5)})
    out = pd.DataFrame(rows).round(4)
    out.to_csv(os.path.join(cfg["data"]["features_dir"], "pretrain_summary.csv"), index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
