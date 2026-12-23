"""
car_removal_results.py
----------------------
Scores the runs saved by car_removal.py, with 95% confidence intervals.

Measures, always on circuits the model has not seen:
    known        names the driver, 2023-24
    stayed       names the driver, 2025, same team as before
    moved        names the driver, 2025, new team
    old_teammate names the driver when only the old teammate is the alternative, 2023-24
    new_teammate tells a driver who moved from the 2025 teammate in the same car.
                 AUC of the driver's own score within each race, 0.5 = guessing
    new_teammate_margin
                 the same, for the driver's score minus the old teammate's. A
                 model that only knows the old car scores both alike, so this
                 is the stricter test of whether the driver carries over
    team_probe   a separate classifier names the team from the embedding, 2023-24

Laps from one race are alike, so the bootstrap resamples whole driver-race
groups (car-race groups for the new_teammate tests) and seeds, not laps.

Usage:
    python src/models/car_removal_results.py
"""

import glob
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut
from xgboost import XGBClassifier

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "features"))

from car_removal import METHODS, MOVED, TEAM_OF, TEAMS, car_of
from cnn_encoder import load_config
from engineer import FEATURE_FUNCTIONS, extract_lap_features

DRIVERS = sorted(TEAM_OF)
OLD_TEAMMATE = {a: b for pair in TEAMS.values() for a, b in (pair, pair[::-1])}
NEW_TEAMMATE = {"HAM": "LEC", "SAI": "ALB", "OCO": "BEA", "HUL": "BOR", "TSU": "VER"}
N_BOOT = 5000


def xgboost_runs(cfg):
    """The 9-feature baseline on the same laps and test circuits, as one more method."""
    files = glob.glob(os.path.join(cfg["openf1"]["dir"], "20*_*", "*.parquet"))
    feats = pd.concat([extract_lap_features(pd.read_parquet(f)) for f in sorted(files)], ignore_index=True)
    feats["Season"] = feats["Season"].astype(int)
    feats["Car"] = [car_of(d, s) for d, s in zip(feats["Driver"], feats["Season"])]
    x = feats[list(FEATURE_FUNCTIONS)].values
    train = ((feats["Season"] < 2025) & feats["Driver"].isin(DRIVERS)).values
    y = feats["Driver"].map({d: i for i, d in enumerate(DRIVERS)}).fillna(-1).astype(int).values
    scores = np.empty((len(x), len(DRIVERS)))
    for train_idx, test_idx in LeaveOneGroupOut().split(x, groups=feats["Race"]):
        train_idx = train_idx[train[train_idx]]
        model = XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05,
                              subsample=0.8, colsample_bytree=0.8, random_state=0)
        model.fit(x[train_idx], y[train_idx])
        scores[test_idx] = model.predict(x[test_idx], output_margin=True)
    out = feats[["Driver", "Season", "Race", "LapNumber", "Car"]].assign(method="xgboost", seed=0, team_probe="")
    out[DRIVERS] = scores
    return out


def groups_of(run):
    """One row per measure and group: the sum of its scores and its weight."""
    scores = run[DRIVERS].values
    column = {d: i for i, d in enumerate(DRIVERS)}
    run = run.assign(hit=np.array(DRIVERS)[scores.argmax(1)] == run["Driver"],
                     team_hit=run["team_probe"] == run["Car"])
    known = run["Driver"].isin(DRIVERS)
    own = run["Driver"].map(column)
    mate = run["Driver"].map(OLD_TEAMMATE).map(column)
    rows = np.flatnonzero(known)
    run["mate_hit"] = False
    run.loc[known, "mate_hit"] = (scores[rows, own[known].astype(int)] > scores[rows, mate[known].astype(int)])
    new, moved = run["Season"] == 2025, run["Driver"].isin(MOVED)

    parts = []
    for measure, mask, col in [("known", ~new, "hit"), ("stayed", new & known & ~moved, "hit"),
                               ("moved", new & moved, "hit"), ("old_teammate", ~new, "mate_hit"),
                               ("team_probe", ~new, "team_hit")]:
        g = run[mask].groupby(["Driver", "Season", "Race"])[col].agg(["sum", "size"]).reset_index()
        parts.append(g.assign(measure=measure, group=g["Driver"] + g["Season"].astype(str) + g["Race"]))
    for driver, teammate in NEW_TEAMMATE.items():
        for race, laps in run[new & run["Driver"].isin([driver, teammate])].groupby("Race"):
            if laps["Driver"].nunique() == 2:
                margin = laps[driver] - laps[OLD_TEAMMATE[driver]]
                for measure, score in [("new_teammate", laps[driver]), ("new_teammate_margin", margin)]:
                    auc = roc_auc_score(laps["Driver"] == driver, score)
                    parts.append(pd.DataFrame([{"Driver": driver, "Season": 2025, "Race": race, "sum": auc,
                                                "size": 1, "measure": measure, "group": driver + race}]))
    return pd.concat(parts).assign(method=run["method"].iloc[0], seed=run["seed"].iloc[0])


def bootstrap(table, rng):
    """Resampled scores, shape (methods, N_BOOT). The same draw of groups is used for every method."""
    groups = sorted(table["group"].unique())
    pick = rng.integers(len(groups), size=(N_BOOT, len(groups)))
    count = np.stack([np.bincount(p, minlength=len(groups)) for p in pick])
    out = {}
    for method, t in table.groupby("method"):
        hits = t.pivot(index="seed", columns="group", values="sum")[groups].values
        size = t.pivot(index="seed", columns="group", values="size")[groups].values
        seeds = rng.integers(len(hits), size=(N_BOOT, len(hits)))
        by_seed = (count @ hits.T) / (count @ size.T)
        out[method] = np.take_along_axis(by_seed, seeds, axis=1).mean(1)
    return out


def main():
    cfg = load_config()
    runs = [groups_of(pd.read_parquet(f)) for f in
            sorted(glob.glob(os.path.join(cfg["openf1"]["dir"], "car_removal", "*.parquet")))]
    runs.append(groups_of(xgboost_runs(cfg)))
    table = pd.concat(runs, ignore_index=True)
    table = table[~((table["method"] == "xgboost") & (table["measure"] == "team_probe"))]

    rng = np.random.default_rng(0)
    rows = []
    for measure, t in table.groupby("measure"):
        boot = bootstrap(t, rng)
        by_seed = t.groupby(["method", "seed"])[["sum", "size"]].sum()
        by_seed = by_seed["sum"] / by_seed["size"]
        for method, draws in boot.items():
            low, high = np.percentile(draws, [2.5, 97.5])
            diff = draws - boot["baseline"]
            rows.append({"measure": measure, "method": method, "score": by_seed[method].mean(),
                         "low": low, "high": high, "seed_min": by_seed[method].min(), "seed_max": by_seed[method].max(),
                         "vs_baseline": by_seed[method].mean() - by_seed["baseline"].mean(),
                         "vs_low": np.percentile(diff, 2.5), "vs_high": np.percentile(diff, 97.5)})
    out = pd.DataFrame(rows).round(4)
    order = {m: i for i, m in enumerate(["xgboost", *METHODS])}
    out = out.sort_values(["measure", "method"], key=lambda c: c.map(order) if c.name == "method" else c)
    out.to_csv(os.path.join(cfg["data"]["features_dir"], "car_removal_summary.csv"), index=False)

    drivers = table[table["measure"].isin(["moved", "new_teammate", "new_teammate_margin"])]
    drivers = drivers.groupby(["measure", "method", "Driver"])[["sum", "size"]].sum()
    drivers = (drivers["sum"] / drivers["size"]).unstack("Driver").round(4)
    drivers.reset_index().to_csv(os.path.join(cfg["data"]["features_dir"], "car_removal_drivers.csv"), index=False)
    pd.set_option("display.width", 200)
    print(out.to_string(index=False))
    print(drivers.to_string())


if __name__ == "__main__":
    main()
