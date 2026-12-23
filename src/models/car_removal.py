"""
car_removal.py
--------------
Can the CNN be made to recognise the driver without the car? Trains the same
encoder in several ways on the full 2023-24 grid, then tests on 2025, when
five of the drivers had a new team. Test circuits are always unseen.

Methods:
    baseline   driver cross-entropy
    dann       + a team classifier behind gradient reversal (Ganin et al., 2016)
    centred    each lap minus the average lap of its car in that race
    centred_dann   both
    teammate   driver loss compares teammates only, + gradient reversal

Every seed is saved as soon as it is done and skipped on the next run.

Usage:
    python src/models/car_removal.py --methods baseline dann --seeds 0 1 2
"""

import argparse
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from cnn_encoder import SEQ_LEN, DriverEncoder, lap_to_array, load_config
from splits import circuit_folds

# 2023-24 teams, under one name per constructor
TEAMS = {
    "Red Bull": ["VER", "PER"], "Mercedes": ["HAM", "RUS"], "Ferrari": ["LEC", "SAI"],
    "McLaren": ["NOR", "PIA"], "Aston Martin": ["ALO", "STR"], "Alpine": ["GAS", "OCO"],
    "Haas": ["HUL", "MAG"], "RB": ["TSU", "RIC"], "Williams": ["ALB", "SAR"],
    "Sauber": ["BOT", "ZHO"],
}
TEAM_OF = {d: t for t, drivers in TEAMS.items() for d in drivers}
MOVED = {"HAM": "Ferrari", "SAI": "Williams", "OCO": "Haas", "HUL": "Sauber", "TSU": "Red Bull"}
ROOKIES = {"BEA": "Haas", "BOR": "Sauber"}   # 2025 teammates of OCO and HUL, never trained on

METHODS = {
    # name: (centred input, teammate-only loss, adversary weight)
    "baseline": (False, False, 0.0),
    "dann_0.1": (False, False, 0.1),
    "dann": (False, False, 0.3),
    "dann_1.0": (False, False, 1.0),
    "centred": (True, False, 0.0),
    "centred_dann": (True, False, 0.3),
    "teammate": (False, True, 0.3),
}
EPOCHS = 15
BATCH = 64


def car_of(driver: str, season: int) -> str:
    if season == 2025:
        return {**TEAM_OF, **MOVED, **ROOKIES}[driver]
    return TEAM_OF[driver]


def load_laps(cfg):
    """Reads one file at a time to keep memory low."""
    of1 = cfg["openf1"]
    x, rows = [], []
    for season in of1["seasons"]:
        for race in of1["circuits"]:
            for driver in {**of1["drivers"], **of1["more_drivers"]}:
                path = os.path.join(of1["dir"], f"{season}_{race.lower()}", f"{driver}.parquet")
                if not os.path.exists(path):
                    continue
                for number, lap in pd.read_parquet(path).groupby("LapNumber"):
                    if len(lap) >= 50:
                        x.append(lap_to_array(lap))
                        rows.append((driver, season, race, number, car_of(driver, season)))
    return np.stack(x), pd.DataFrame(rows, columns=["Driver", "Season", "Race", "LapNumber", "Car"])


def centre_by_car(x: np.ndarray, meta: pd.DataFrame) -> np.ndarray:
    """
    Subtract the average lap of each car in each race. Both drivers count
    equally, so the one with more laps does not pull the average.
    """
    out = np.empty_like(x)
    for _, car in meta.groupby(["Season", "Race", "Car"]):
        means = [x[g.index].mean(axis=0) for _, g in car.groupby("Driver")]
        out[car.index] = x[car.index] - np.mean(means, axis=0)
    return out


class ReverseGrad(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight):
        ctx.weight = weight
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return -ctx.weight * grad, None


def driver_loss(logits, y, teammates):
    """With teammates given, only drivers from the same team compete."""
    if teammates is not None:
        logits = logits.masked_fill(~teammates[y], -1e9)
    return F.cross_entropy(logits, y)


def fit(x, y, team, train_idx, val_idx, teammates, adversary, seed, device):
    """Returns the model from the epoch with the lowest driver loss on the validation circuit."""
    torch.manual_seed(seed)
    n_teams = int(team.max()) + 1
    model = DriverEncoder(x.shape[1], SEQ_LEN, 32, int(y.max()) + 1).to(device)
    critic = nn.Sequential(nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, n_teams)).to(device)
    params = list(model.parameters()) + list(critic.parameters())
    steps = len(train_idx) // BATCH
    opt = torch.optim.Adam(params, lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=EPOCHS * steps)

    best, best_state = np.inf, None
    for epoch in range(EPOCHS):
        model.train()
        order = train_idx[torch.randperm(len(train_idx)).numpy()]
        for i in range(steps):
            idx = order[i * BATCH:(i + 1) * BATCH]
            progress = (epoch * steps + i) / (EPOCHS * steps)
            weight = adversary * (2 / (1 + np.exp(-10 * progress)) - 1)   # schedule from the DANN paper
            emb = model.bottleneck(model.encoder(torch.from_numpy(x[idx]).to(device)))
            loss = driver_loss(model.classifier(emb), y[idx], teammates)
            if adversary:
                loss = loss + F.cross_entropy(critic(ReverseGrad.apply(emb, weight)), team[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()

        if adversary and epoch < EPOCHS // 2:
            continue                     # the adversary is still being phased in
        model.eval()
        logits = predict(model, x[val_idx], device)[1]
        val = driver_loss(torch.from_numpy(logits).to(device), y[val_idx], teammates).item()
        if val < best:
            best, best_state = val, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model.eval()


def predict(model, x, device):
    emb, logits = [], []
    with torch.no_grad():
        for i in range(0, len(x), 256):
            e = model.get_embedding(torch.from_numpy(x[i:i + 256]).to(device))
            emb.append(e.cpu().numpy())
            logits.append(model.classifier(e).cpu().numpy())
    return np.concatenate(emb), np.concatenate(logits)


def run(x, meta, method, seed, device):
    """Out-of-circuit scores for every lap, and a team probe on the embeddings."""
    centred, teammate_only, adversary = METHODS[method]
    if centred:
        x = centre_by_car(x, meta)
    drivers = sorted(TEAM_OF)
    known = meta["Driver"].isin(drivers).values
    y = torch.from_numpy(meta["Driver"].map({d: i for i, d in enumerate(drivers)}).fillna(0).values.astype(int)).to(device)
    team_names = sorted(TEAMS)
    team = torch.from_numpy(meta["Car"].map({t: i for i, t in enumerate(team_names)}).values.astype(int)).to(device)
    teammates = torch.tensor([[TEAM_OF[a] == TEAM_OF[b] for b in drivers] for a in drivers], device=device)
    past = (meta["Season"] < 2025).values & known

    logits = np.empty((len(x), len(drivers)), dtype=np.float32)
    probe = np.full(len(x), "", dtype=object)
    for _, _, train_idx, val_idx, test_idx in circuit_folds(meta["Race"].values):
        train_idx, val_idx = train_idx[past[train_idx]], val_idx[past[val_idx]]
        model = fit(x, y, team, train_idx, val_idx, teammates if teammate_only else None, adversary, seed, device)
        emb, logits[test_idx] = predict(model, x[test_idx], device)
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
        clf.fit(predict(model, x[train_idx], device)[0], meta["Car"].values[train_idx])
        probe[test_idx] = clf.predict(emb)
    out = meta.assign(method=method, seed=seed, team_probe=probe)
    out[drivers] = logits.round(3)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--methods", nargs="+", default=list(METHODS), choices=list(METHODS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)

    cfg = load_config()
    out_dir = os.path.join(cfg["openf1"]["dir"], "car_removal")
    os.makedirs(out_dir, exist_ok=True)
    x, meta = load_laps(cfg)
    # On a Mac the CPU is as fast as the GPU for a model this small, and uses less memory
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[data] {len(x)} laps on {device}", flush=True)
    for seed in args.seeds:
        for method in args.methods:
            path = os.path.join(out_dir, f"{method}_{seed}.parquet")
            if os.path.exists(path):
                continue
            out = run(x, meta, method, seed, device)
            out.to_parquet(path, index=False)
            drivers = sorted(TEAM_OF)
            hit = out[drivers].values.argmax(1) == out["Driver"].map({d: i for i, d in enumerate(drivers)})
            new = out["Season"] == 2025
            moved = out["Driver"].isin(MOVED)
            print(f"{method:<13} seed {seed}  2023-24 {hit[~new].mean():.3f}  "
                  f"2025 stayed {hit[new & ~moved & out['Driver'].isin(drivers)].mean():.3f}  "
                  f"2025 moved {hit[new & moved].mean():.3f}  "
                  f"team probe {(out['team_probe'] == out['Car'])[~new].mean():.3f}", flush=True)


if __name__ == "__main__":
    main()
