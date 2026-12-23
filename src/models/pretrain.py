"""
pretrain.py
-----------
Does self-supervised pretraining help? A small Transformer learns to fill in
hidden parts of unlabelled 2023-24 laps, then is fine-tuned to name the
driver, using all or only a few labelled laps per driver and race. It is
compared with the same Transformer without pretraining and with the CNN.

The test circuit is left out of pretraining as well as fine-tuning. Every
seed is saved as soon as it is done and skipped on the next run.

Usage:
    python src/models/pretrain.py --seeds 0 1 2
"""

import argparse
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from car_removal import TEAM_OF, load_laps
from cnn_encoder import SEQ_LEN, DriverEncoder, load_config
from splits import circuit_folds

PATCH = 15                    # samples per token, so 50 tokens per lap
DIM, DEPTH, HEADS = 96, 4, 4
MASK_SHARE = 0.5
LAPS_PER_RACE = [2, 5, None]  # labelled laps per driver and race; None = all


class LapTransformer(nn.Module):
    def __init__(self, n_channels: int, n_classes: int):
        super().__init__()
        self.embed = nn.Linear(n_channels * PATCH, DIM)
        self.position = nn.Parameter(torch.randn(1, SEQ_LEN // PATCH, DIM) * 0.02)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, DIM))
        layer = nn.TransformerEncoderLayer(DIM, HEADS, DIM * 4, dropout=0.1, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(layer, DEPTH, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(DIM)
        self.fill_in = nn.Linear(DIM, n_channels * PATCH)
        self.classifier = nn.Linear(DIM, n_classes)

    @staticmethod
    def patches(x):
        n, channels, _ = x.shape
        return x.reshape(n, channels, -1, PATCH).transpose(1, 2).reshape(n, -1, channels * PATCH)

    def tokens(self, patches, mask=None):
        h = self.embed(patches)
        if mask is not None:
            h = torch.where(mask[..., None], self.mask_token, h)
        return self.norm(self.blocks(h + self.position))

    def forward(self, x):
        return self.classifier(self.tokens(self.patches(x)).mean(dim=1))

    def reconstruction_loss(self, x):
        patches = self.patches(x)
        mask = torch.rand(patches.shape[:2], device=x.device) < MASK_SHARE
        return F.mse_loss(self.fill_in(self.tokens(patches, mask))[mask], patches[mask])


def batches(idx, size):
    order = idx[torch.randperm(len(idx)).numpy()]
    return [order[i:i + size] for i in range(0, max(1, len(order) - size + 1), size)]


def pretrain(model, x, idx, epochs):
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    steps = epochs * len(batches(idx, 128))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps)
    model.train()
    for _ in range(epochs):
        for b in batches(idx, 128):
            loss = model.reconstruction_loss(x[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    return loss.item()


def fine_tune(model, x, y, train_idx, val_idx, lr, steps):
    """Fixed number of steps, so small label budgets are not trained for less."""
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps)
    best, best_state, step = np.inf, None, 0
    while step < steps:
        for b in batches(train_idx, 64):
            model.train()
            loss = F.cross_entropy(model(x[b]), y[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            step += 1
            if step % 100 == 0 or step == steps:
                val = F.cross_entropy(logits_of(model, x, val_idx), y[val_idx]).item()
                if val < best:
                    best, best_state = val, {k: v.clone() for k, v in model.state_dict().items()}
            if step == steps:
                break
    model.load_state_dict(best_state)


def logits_of(model, x, idx):
    model.eval()
    with torch.no_grad():
        return torch.cat([model(x[idx[i:i + 512]]) for i in range(0, len(idx), 512)])


def few_laps(meta, idx, laps, seed):
    if laps is None:
        return idx
    sub = meta.iloc[idx].sample(frac=1, random_state=seed)
    return np.sort(sub.groupby(["Driver", "Season", "Race"]).head(laps).index.values)


def run(x, meta, seed, device, pretrain_epochs, steps):
    drivers = sorted(TEAM_OF)
    y = torch.tensor(meta["Driver"].map({d: i for i, d in enumerate(drivers)}).values, device=device)
    rows = []
    for test, _, train_idx, val_idx, test_idx in circuit_folds(meta["Race"].values):
        torch.manual_seed(seed)
        base = LapTransformer(x.shape[1], len(drivers)).to(device)
        fresh = {k: v.clone() for k, v in base.state_dict().items()}
        loss = pretrain(base, x, train_idx, pretrain_epochs)
        for laps in LAPS_PER_RACE:
            labelled = few_laps(meta, train_idx, laps, seed)
            for name in ("transformer_pretrained", "transformer", "cnn"):
                torch.manual_seed(seed)
                if name == "cnn":
                    model = DriverEncoder(x.shape[1], SEQ_LEN, 32, len(drivers)).to(device)
                else:
                    model = LapTransformer(x.shape[1], len(drivers)).to(device)
                    model.load_state_dict(base.state_dict() if name.endswith("pretrained") else fresh)
                fine_tune(model, x, y, labelled, val_idx, 3e-3 if name == "cnn" else 5e-4, steps)
                pred = logits_of(model, x, test_idx).argmax(1).cpu().numpy()
                rows.append(meta.iloc[test_idx][["Driver", "Season", "Race", "LapNumber"]].assign(
                    model=name, laps_per_race=laps or 0, seed=seed, pred=np.array(drivers)[pred]))
                print(f"seed {seed} test {test:<12} laps {laps or 'all'}  {name:<23} "
                      f"{(rows[-1]['pred'] == rows[-1]['Driver']).mean():.3f}  "
                      f"(pretrain loss {loss:.4f})", flush=True)
    return pd.concat(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--pretrain-epochs", type=int, default=200)
    parser.add_argument("--steps", type=int, default=1500)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = load_config()
    out_dir = os.path.join(cfg["openf1"]["dir"], "pretrain")
    os.makedirs(out_dir, exist_ok=True)

    x, meta = load_laps(cfg)
    keep = np.flatnonzero((meta["Season"] < 2025) & meta["Driver"].isin(TEAM_OF))
    x, meta = torch.from_numpy(x[keep]).to(device), meta.iloc[keep].reset_index(drop=True)
    print(f"[data] {len(x)} laps on {device}", flush=True)
    for seed in args.seeds:
        path = os.path.join(out_dir, f"{seed}.parquet")
        if not os.path.exists(path):
            run(x, meta, seed, device, args.pretrain_epochs, args.steps).to_parquet(path, index=False)


if __name__ == "__main__":
    main()
