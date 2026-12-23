"""
contrastive_encoder.py
-----------------------
Trains the same 1D-CNN architecture as cnn_encoder.py, but with a
Supervised Contrastive (SupCon) loss instead of cross-entropy.

Cross-entropy trains the encoder indirectly — the embedding is a
byproduct of learning to classify. SupCon trains it directly: pull
same-driver laps together and push different-driver laps apart in
embedding space, with no classifier head involved at all. This
typically produces embeddings that generalize better with small
datasets, since the objective matches what we actually want (a
clustered embedding space) rather than a proxy (classification logits).

Uses the same held-out-circuit split as cnn_encoder.py so the two
approaches are directly comparable on cross-circuit generalization.

Usage:
    python src/models/contrastive_encoder.py
"""

import copy
import os
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Sampler
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import silhouette_score
from sklearn.neighbors import KNeighborsClassifier

from cnn_encoder import (
    load_config, load_raw_telemetry, build_sequences,
    TelemetryDataset, get_device, lap_metadata, SEQ_LEN,
)
from splits import circuit_folds, circuit_of

EPOCHS = 30


# ─────────────────────────────────────────────
# Model — same conv backbone as DriverEncoder, but the forward pass
# returns an L2-normalized embedding, no classifier head.
# ─────────────────────────────────────────────

class ContrastiveEncoder(nn.Module):
    def __init__(self, n_channels: int, embedding_dim: int):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(n_channels, 32, kernel_size=7, padding=3),
            nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2),

            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2),

            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128), nn.ReLU(), nn.AdaptiveAvgPool1d(1),
        )
        self.projector = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, embedding_dim),
        )

    def forward(self, x):
        features  = self.encoder(x)
        embedding = self.projector(features)
        return F.normalize(embedding, dim=1)


# ─────────────────────────────────────────────
# Supervised Contrastive Loss (Khosla et al., 2020)
# For each anchor, positives = all other samples in the batch with the
# same label. Pulls all same-driver embeddings together, pushes all
# different-driver embeddings apart — richer signal than triplet loss,
# which only looks at one positive/negative pair at a time.
# ─────────────────────────────────────────────

class SupConLoss(nn.Module):
    def __init__(self, temperature: float = 0.1):
        super().__init__()
        self.temperature = temperature

    def forward(self, embeddings, labels):
        device = embeddings.device
        sim = torch.matmul(embeddings, embeddings.T) / self.temperature

        # numerical stability
        sim = sim - sim.max(dim=1, keepdim=True).values.detach()

        labels = labels.contiguous().view(-1, 1)
        same_label = torch.eq(labels, labels.T).float().to(device)
        self_mask = torch.eye(len(labels), device=device)
        positive_mask = same_label - self_mask  # exclude self as its own positive

        exp_sim = torch.exp(sim) * (1 - self_mask)  # exclude self from denominator
        log_prob = sim - torch.log(exp_sim.sum(dim=1, keepdim=True) + 1e-12)

        n_positives = positive_mask.sum(dim=1)
        valid = n_positives > 0
        mean_log_prob_pos = (positive_mask * log_prob).sum(dim=1)[valid] / n_positives[valid]

        return -mean_log_prob_pos.mean()


# ─────────────────────────────────────────────
# Class-balanced batch sampler — SupCon needs multiple positives per
# anchor in every batch, so plain random shuffling isn't reliable
# with only 6 classes. This guarantees every batch has ~equal
# representation from each driver.
# ─────────────────────────────────────────────

class BalancedBatchSampler(Sampler):
    def __init__(self, labels: np.ndarray, batch_size: int, samples_per_class: int = 8):
        self.labels = labels
        self.classes = np.unique(labels)
        self.samples_per_class = samples_per_class
        self.batch_size = len(self.classes) * samples_per_class
        self.class_indices = {c: np.where(labels == c)[0] for c in self.classes}
        self.n_batches = len(labels) // self.batch_size

    def __iter__(self):
        for _ in range(self.n_batches):
            batch = []
            for c in self.classes:
                idx = np.random.choice(self.class_indices[c], self.samples_per_class, replace=False)
                batch.extend(idx.tolist())
            np.random.shuffle(batch)
            yield batch

    def __len__(self):
        return self.n_batches


def embed(model, sequences, device):
    model.eval()
    with torch.no_grad():
        return np.concatenate([
            model(torch.tensor(sequences[i:i + 256]).to(device)).cpu().numpy()
            for i in range(0, len(sequences), 256)
        ])


def knn_predict(model, sequences, labels, train_idx, eval_idx, device):
    """k-NN probe: fit on training embeddings, predict the held-out laps."""
    knn = KNeighborsClassifier(n_neighbors=5, metric="cosine")
    knn.fit(embed(model, sequences[train_idx], device), labels[train_idx])
    return knn.predict(embed(model, sequences[eval_idx], device))


def fit(sequences, labels, train_idx, val_idx, embedding_dim, device, epochs=EPOCHS):
    """
    Train one encoder. With val_idx, returns the checkpoint with the best
    k-NN validation accuracy; without it, the weights after the last epoch.
    """
    model = ContrastiveEncoder(sequences.shape[1], embedding_dim).to(device)
    criterion = SupConLoss(temperature=0.1)
    optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)

    n_classes = len(np.unique(labels[train_idx]))
    sampler = BalancedBatchSampler(labels[train_idx], batch_size=n_classes * 8, samples_per_class=8)
    loader = DataLoader(TelemetryDataset(sequences[train_idx], labels[train_idx]), batch_sampler=sampler)

    history, best_acc, best_epoch, best_state = [], -1.0, epochs, None
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss, total = 0.0, 0
        for X_batch, y_batch in loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            loss = criterion(model(X_batch), y_batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(y_batch)
            total += len(y_batch)
        train_loss = total_loss / total
        scheduler.step(train_loss)

        row = {"epoch": epoch, "train_loss": train_loss}
        if val_idx is not None:
            pred = knn_predict(model, sequences, labels, train_idx, val_idx, device)
            row["val_knn_acc"] = (pred == labels[val_idx]).mean()
            if row["val_knn_acc"] > best_acc:
                best_acc, best_epoch = row["val_knn_acc"], epoch
                best_state = copy.deepcopy(model.state_dict())
        history.append(row)

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history, best_epoch


def main():
    config = load_config()
    embedding_dim = config["model"]["embedding_dim"]
    seed          = config["model"]["random_seed"]
    models_dir    = os.path.join("outputs", "models")
    features_dir  = config["data"]["features_dir"]
    os.makedirs(models_dir, exist_ok=True)

    torch.manual_seed(seed)
    np.random.seed(seed)
    device = get_device()
    print(f"[device] Using: {device}")

    df = load_raw_telemetry(config["data"]["processed_dir"], config["races"], config["drivers"])
    sequences, labels_str, lap_meta = build_sequences(df, SEQ_LEN)
    le = LabelEncoder()
    labels = le.fit_transform(labels_str)
    meta = lap_metadata(lap_meta)
    circuits = meta["Race"].map(circuit_of).values

    # Leave-one-circuit-out evaluation
    oof_pred = np.empty(len(labels), dtype=int)
    folds, history = [], []
    for test, val, train_idx, val_idx, test_idx in circuit_folds(circuits):
        model, fold_history, best_epoch = fit(
            sequences, labels, train_idx, val_idx, embedding_dim, device)
        pred = knn_predict(model, sequences, labels, train_idx, test_idx, device)
        oof_pred[test_idx] = pred
        folds.append({
            "test_circuit": test, "val_circuit": val, "n_test": len(test_idx),
            "best_epoch": best_epoch,
            "val_acc": max(h["val_knn_acc"] for h in fold_history),
            "test_acc": (pred == labels[test_idx]).mean(),
            "test_silhouette": silhouette_score(
                embed(model, sequences[test_idx], device), labels[test_idx], metric="cosine"),
        })
        history += [{"test_circuit": test, **h} for h in fold_history]
        print(f"[fold] test {test:<12} val {val:<12} epoch {best_epoch:2d}  "
              f"val {folds[-1]['val_acc']:.3f}  test {folds[-1]['test_acc']:.3f}", flush=True)

    folds = pd.DataFrame(folds)
    print(f"\n[result] Held-out circuit k-NN accuracy: {(oof_pred == labels).mean():.4f}")

    folds.to_csv(os.path.join(features_dir, "all_races_contrastive_folds.csv"), index=False)
    pd.DataFrame(history).to_csv(
        os.path.join(features_dir, "all_races_contrastive_history.csv"), index=False)
    meta.assign(pred=le.inverse_transform(oof_pred)).to_csv(
        os.path.join(features_dir, "all_races_contrastive_oof_predictions.csv"), index=False)

    # Final encoder: all laps, for as long as the folds typically needed
    epochs = int(folds["best_epoch"].median())
    print(f"\n[train] Fitting final encoder on all laps for {epochs} epochs...")
    model, _, _ = fit(sequences, labels, np.arange(len(labels)), None,
                      embedding_dim, device, epochs=epochs)
    torch.save(model.state_dict(), os.path.join(models_dir, "all_races_contrastive_encoder.pt"))
    joblib.dump(le, os.path.join(models_dir, "all_races_contrastive_label_encoder.pkl"))

    embed_df = pd.DataFrame(embed(model, sequences, device),
                            columns=[f"dim_{i}" for i in range(embedding_dim)])
    pd.concat([embed_df, meta], axis=1).to_csv(
        os.path.join(features_dir, "all_races_contrastive_embeddings.csv"), index=False)
    print("[saved] Model and embeddings")


if __name__ == "__main__":
    main()
