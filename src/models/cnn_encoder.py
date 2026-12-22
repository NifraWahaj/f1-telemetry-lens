"""
cnn_encoder.py
--------------
Trains a 1D-CNN on raw telemetry sequences to produce a 32-dimensional
embedding (fingerprint) per lap. The embedding is the bottleneck layer —
we train with cross-entropy on driver ID, then throw away the classifier
head and keep only the encoder.

Architecture:
    Input: (batch, channels, seq_len)  — 4 channels, 750 timesteps
        → Conv1d(4, 32, kernel=7) + BatchNorm + ReLU + MaxPool
        → Conv1d(32, 64, kernel=5) + BatchNorm + ReLU + MaxPool
        → Conv1d(64, 128, kernel=3) + BatchNorm + ReLU + MaxPool
        → GlobalAveragePool  →  (batch, 128)
        → Linear(128, 32)    →  embedding  (batch, 32)
        → Linear(32, n_classes)  →  logits for training

Evaluation is leave-one-circuit-out: each fold trains on four circuits, picks
its checkpoint on a fifth and is scored once on the sixth. The saved encoder
is then trained on all laps.

Usage:
    python src/models/cnn_encoder.py
"""

import copy
import os
import joblib
import yaml
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import silhouette_score

from splits import circuit_folds, circuit_of


# ─────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────

def load_config(config_path: str = "config.yaml") -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


# ─────────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────────

RAW_TELEMETRY_CHANNELS = ["Throttle", "Brake", "Speed", "nGear", "RPM"]
# RPM excluded: it's ~fixed by the power unit (car/team), not driving style,
# and including it inflates cross-circuit accuracy from car fingerprinting
# rather than genuine driver-style generalization. See README limitations.
TELEMETRY_CHANNELS = ["Throttle", "Brake", "Speed", "nGear"]
SEQ_LEN = 750  # every lap is resampled to this length
DISCRETE_CHANNELS = {"Brake", "nGear"}
EPOCHS = 30


def load_raw_telemetry(processed_dir: str, races: list, drivers: list) -> pd.DataFrame:
    """Load and concatenate telemetry across every configured race."""
    dfs = []
    for race_cfg in races:
        race_tag = f"{race_cfg['year']}_{race_cfg['race'].lower()}"
        for driver in drivers:
            path = os.path.join(processed_dir, race_tag, f"{driver}.parquet")
            if not os.path.exists(path):
                print(f"  [warn] Missing {path}, skipping")
                continue
            df = pd.read_parquet(path)
            dfs.append(df)
    return pd.concat(dfs, ignore_index=True)


def resample(signal: np.ndarray, seq_len: int, discrete: bool = False) -> np.ndarray:
    """
    Stretch or squeeze a lap to seq_len samples so it always covers the whole
    lap. Discrete channels take the nearest sample to avoid values like gear 3.5.
    """
    pos = np.linspace(0, len(signal) - 1, seq_len)
    if discrete:
        return signal[np.rint(pos).astype(int)]
    return np.interp(pos, np.arange(len(signal)), signal).astype(signal.dtype)


def build_sequences(df: pd.DataFrame, seq_len: int) -> tuple:
    """
    For each (Driver, Race, LapNumber) group, extract the telemetry channels,
    normalize each channel to [0, 1], and resample to seq_len.

    Returns:
        sequences: np.array of shape (n_laps, n_channels, seq_len)
        labels:    list of driver strings, one per lap
        lap_meta:  list of (driver, race_id, lap_number) tuples
    """
    sequences = []
    labels    = []
    lap_meta  = []

    has_race = "Race" in df.columns and "Season" in df.columns
    group_cols = ["Driver", "Season", "Race", "LapNumber"] if has_race else ["Driver", "LapNumber"]

    # Per-channel min/max for normalization (computed across all drivers/races)
    channel_stats = {}
    for ch in TELEMETRY_CHANNELS:
        if ch in df.columns:
            ch_vals = df[ch].astype(float)
            channel_stats[ch] = (ch_vals.min(), ch_vals.max())

    for group_key, lap_df in df.groupby(group_cols):
        if len(lap_df) < 50:
            continue

        vals = dict(zip(group_cols, group_key if isinstance(group_key, tuple) else (group_key,)))
        driver = vals["Driver"]
        race_id = f"{vals['Season']}_{vals['Race']}" if has_race else "unknown"

        channels = []
        for ch in TELEMETRY_CHANNELS:
            if ch not in lap_df.columns:
                channels.append(np.zeros(seq_len))
                continue

            signal = lap_df[ch].fillna(0).values.astype(np.float32)

            # Normalize to [0, 1]
            ch_min, ch_max = channel_stats[ch]
            if ch_max > ch_min:
                signal = (signal - ch_min) / (ch_max - ch_min)

            signal = resample(signal, seq_len, discrete=ch in DISCRETE_CHANNELS)
            channels.append(signal)

        seq = np.stack(channels, axis=0)  # (n_channels, seq_len)
        sequences.append(seq)
        labels.append(driver)
        lap_meta.append((driver, race_id, vals["LapNumber"]))

    sequences = np.array(sequences, dtype=np.float32)
    print(f"[sequences] Shape: {sequences.shape}  |  Labels: {len(labels)}  |  Races: {len(set(m[1] for m in lap_meta))}")
    return sequences, labels, lap_meta


class TelemetryDataset(Dataset):
    def __init__(self, sequences: np.ndarray, labels: np.ndarray):
        self.X = torch.tensor(sequences, dtype=torch.float32)
        self.y = torch.tensor(labels,    dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# ─────────────────────────────────────────────
# Model
# ─────────────────────────────────────────────

class DriverEncoder(nn.Module):
    """
    1D-CNN that maps a raw telemetry sequence to a 32-dim embedding.
    The encoder (everything before the final classifier head) is what
    we extract for UMAP visualization.
    """
    def __init__(self, n_channels: int, seq_len: int, embedding_dim: int, n_classes: int):
        super().__init__()

        self.encoder = nn.Sequential(
            # Block 1
            nn.Conv1d(n_channels, 32, kernel_size=7, padding=3),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),          # seq_len → 375

            # Block 2
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),          # 375 → 187

            # Block 3
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),              # → (batch, 128, 1)
        )

        self.bottleneck = nn.Sequential(
            nn.Flatten(),                         # → (batch, 128)
            nn.Linear(128, embedding_dim),        # → (batch, 32)
            nn.ReLU(),
        )

        self.classifier = nn.Linear(embedding_dim, n_classes)

    def forward(self, x):
        features   = self.encoder(x)
        embedding  = self.bottleneck(features)
        logits     = self.classifier(embedding)
        return logits

    def get_embedding(self, x):
        """Extract 32-dim embedding without the classifier head."""
        with torch.no_grad():
            features  = self.encoder(x)
            embedding = self.bottleneck(features)
        return embedding


# ─────────────────────────────────────────────
# Training
# ─────────────────────────────────────────────

def train(model, loader, optimizer, criterion, device):
    model.train()
    total_loss, total_correct, total = 0, 0, 0
    for X_batch, y_batch in loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        optimizer.zero_grad()
        logits = model(X_batch)
        loss   = criterion(logits, y_batch)
        loss.backward()
        optimizer.step()
        total_loss    += loss.item() * len(y_batch)
        total_correct += (logits.argmax(1) == y_batch).sum().item()
        total         += len(y_batch)
    return total_loss / total, total_correct / total


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, total_correct, total = 0, 0, 0
    with torch.no_grad():
        for X_batch, y_batch in loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            logits = model(X_batch)
            loss   = criterion(logits, y_batch)
            total_loss    += loss.item() * len(y_batch)
            total_correct += (logits.argmax(1) == y_batch).sum().item()
            total         += len(y_batch)
    return total_loss / total, total_correct / total


def fit(sequences, labels, train_idx, val_idx, n_classes, embedding_dim, device, epochs=EPOCHS):
    """
    Train one encoder. With val_idx, returns the checkpoint with the best
    validation accuracy; without it, returns the weights after the last epoch.
    """
    model = DriverEncoder(sequences.shape[1], SEQ_LEN, embedding_dim, n_classes).to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
    criterion = nn.CrossEntropyLoss()

    train_loader = DataLoader(TelemetryDataset(sequences[train_idx], labels[train_idx]),
                              batch_size=32, shuffle=True)
    val_loader = None
    if val_idx is not None:
        val_loader = DataLoader(TelemetryDataset(sequences[val_idx], labels[val_idx]), batch_size=256)

    history, best_acc, best_epoch, best_state = [], -1.0, epochs, None
    for epoch in range(1, epochs + 1):
        train_loss, train_acc = train(model, train_loader, optimizer, criterion, device)
        row = {"epoch": epoch, "train_loss": train_loss, "train_acc": train_acc}
        if val_loader is None:
            scheduler.step(train_loss)
        else:
            val_loss, val_acc = evaluate(model, val_loader, criterion, device)
            scheduler.step(val_loss)
            row.update(val_loss=val_loss, val_acc=val_acc)
            if val_acc > best_acc:
                best_acc, best_epoch = val_acc, epoch
                best_state = copy.deepcopy(model.state_dict())
        history.append(row)

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, history, best_epoch


def predict(model, sequences, device):
    """Returns (embeddings, predicted class) for every sequence."""
    embeddings, preds = [], []
    with torch.no_grad():
        for start in range(0, len(sequences), 256):
            emb = model.get_embedding(torch.tensor(sequences[start:start + 256]).to(device))
            embeddings.append(emb.cpu().numpy())
            preds.append(model.classifier(emb).argmax(1).cpu().numpy())
    return np.concatenate(embeddings), np.concatenate(preds)


def get_device():
    return torch.device("mps" if torch.backends.mps.is_available()
                        else "cuda" if torch.cuda.is_available()
                        else "cpu")


def lap_metadata(lap_meta) -> pd.DataFrame:
    return pd.DataFrame(lap_meta, columns=["Driver", "Race", "LapNumber"])


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────

def main():
    config = load_config()
    embedding_dim = config["model"]["embedding_dim"]
    seed          = config["model"]["random_seed"]
    models_dir    = os.path.join("outputs", "models")
    features_dir  = config["data"]["features_dir"]
    os.makedirs(models_dir, exist_ok=True)

    torch.manual_seed(seed)
    device = get_device()
    print(f"[device] Using: {device}")

    df = load_raw_telemetry(config["data"]["processed_dir"], config["races"], config["drivers"])
    sequences, labels_str, lap_meta = build_sequences(df, SEQ_LEN)
    le = LabelEncoder()
    labels = le.fit_transform(labels_str)
    n_classes = len(le.classes_)
    meta = lap_metadata(lap_meta)
    circuits = meta["Race"].map(circuit_of).values

    # Leave-one-circuit-out evaluation
    oof_pred = np.empty(len(labels), dtype=int)
    folds, history = [], []
    for test, val, train_idx, val_idx, test_idx in circuit_folds(circuits):
        model, fold_history, best_epoch = fit(
            sequences, labels, train_idx, val_idx, n_classes, embedding_dim, device)
        emb, pred = predict(model, sequences[test_idx], device)
        oof_pred[test_idx] = pred
        folds.append({
            "test_circuit": test, "val_circuit": val, "n_test": len(test_idx),
            "best_epoch": best_epoch,
            "val_acc": max(h["val_acc"] for h in fold_history),
            "test_acc": (pred == labels[test_idx]).mean(),
            "test_silhouette": silhouette_score(emb, labels[test_idx]),
        })
        history += [{"test_circuit": test, **h} for h in fold_history]
        print(f"[fold] test {test:<12} val {val:<12} epoch {best_epoch:2d}  "
              f"val {folds[-1]['val_acc']:.3f}  test {folds[-1]['test_acc']:.3f}", flush=True)

    folds = pd.DataFrame(folds)
    print(f"\n[result] Held-out circuit accuracy: {(oof_pred == labels).mean():.4f}")

    folds.to_csv(os.path.join(features_dir, "all_races_cnn_folds.csv"), index=False)
    pd.DataFrame(history).to_csv(os.path.join(features_dir, "all_races_cnn_history.csv"), index=False)
    meta.assign(pred=le.inverse_transform(oof_pred)).to_csv(
        os.path.join(features_dir, "all_races_cnn_oof_predictions.csv"), index=False)

    # Final encoder: all laps, for as long as the folds typically needed
    epochs = int(folds["best_epoch"].median())
    print(f"\n[train] Fitting final encoder on all laps for {epochs} epochs...")
    model, _, _ = fit(sequences, labels, np.arange(len(labels)), None,
                      n_classes, embedding_dim, device, epochs=epochs)
    torch.save(model.state_dict(), os.path.join(models_dir, "all_races_cnn_encoder.pt"))
    joblib.dump(le, os.path.join(models_dir, "all_races_cnn_label_encoder.pkl"))

    embeddings, _ = predict(model, sequences, device)
    embed_df = pd.DataFrame(embeddings, columns=[f"dim_{i}" for i in range(embedding_dim)])
    pd.concat([embed_df, meta], axis=1).to_csv(
        os.path.join(features_dir, "all_races_embeddings.csv"), index=False)

    import umap  # slow to import, only needed here
    coords = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=seed).fit_transform(embeddings)
    meta.assign(umap_x=coords[:, 0], umap_y=coords[:, 1]).to_csv(
        os.path.join(features_dir, "all_races_umap_coords.csv"), index=False)
    print("[saved] Model, embeddings and UMAP coordinates")


if __name__ == "__main__":
    main()
