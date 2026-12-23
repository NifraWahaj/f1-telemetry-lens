"""
Regenerate the README result figures from the saved 12-race pipeline artefacts.

Reads only the CSVs written by baseline.py, cnn_encoder.py and
contrastive_encoder.py, so it runs in seconds without retraining anything.

Usage (from project root):
    python src/viz/make_figures.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

FEATURES_DIR = Path("data/features")
OUT_DIR = Path("outputs/figures")

DRIVERS = ["VER", "NOR", "ALO", "SAI", "LEC", "HAM"]
DRIVER_COLORS = {
    "VER": "#3b82f6", "HAM": "#a78bfa", "ALO": "#f87171",
    "LEC": "#f97316", "SAI": "#facc15", "NOR": "#34d399",
}
BG, PANEL, TEXT, MUTED, GRID, ACCENT = (
    "#08080e", "#0f0f18", "#dddde8", "#8a8aa0", "#22222e", "#e10600",
)

plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": PANEL, "savefig.facecolor": BG,
    "text.color": TEXT, "axes.labelcolor": MUTED, "axes.edgecolor": GRID,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": False,
    "font.size": 11, "axes.titlesize": 13, "axes.titleweight": "bold",
    "axes.titlecolor": TEXT, "axes.titlepad": 12,
})


def _save(fig, name):
    path = OUT_DIR / name
    fig.savefig(path, dpi=160, bbox_inches="tight", pad_inches=0.3)
    plt.close(fig)
    print(f"  wrote {path}")


def confusion_matrices():
    oof = pd.read_csv(FEATURES_DIR / "all_races_oof_predictions.csv")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6))
    for ax, col, title in [
        (axes[0], "oof_pred_intrack", "Same-circuit (stratified 5-fold)"),
        (axes[1], "oof_pred_crosscircuit", "Cross-circuit (leave-one-circuit-out)"),
    ]:
        cm = confusion_matrix(oof["Driver"], oof[col], labels=DRIVERS, normalize="true")
        acc = (oof["Driver"] == oof[col]).mean()
        ax.imshow(cm, cmap="Reds", vmin=0, vmax=1)
        for i in range(len(DRIVERS)):
            for j in range(len(DRIVERS)):
                ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=10,
                        color="white" if cm[i, j] > 0.5 else "#1a1a24",
                        fontweight="bold" if i == j else "normal")
        ax.set_xticks(range(len(DRIVERS)), DRIVERS)
        ax.set_yticks(range(len(DRIVERS)), DRIVERS)
        for lbl in ax.get_xticklabels() + ax.get_yticklabels():
            lbl.set_color(DRIVER_COLORS[lbl.get_text()])
            lbl.set_fontweight("bold")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(f"{title}  ·  {acc:.1%}")
    fig.suptitle("XGBoost out-of-fold recall: 3,582 laps, 6 drivers, 12 races",
                 color=TEXT, fontsize=14, fontweight="bold", y=1.02)
    _save(fig, "results_confusion_matrix.png")


def umap_embedding():
    coords = pd.read_csv(FEATURES_DIR / "all_races_umap_coords.csv")
    fig, ax = plt.subplots(figsize=(10, 7.5))
    for drv in DRIVERS:
        d = coords[coords["Driver"] == drv]
        ax.scatter(d["umap_x"], d["umap_y"], s=7, alpha=0.65, color=DRIVER_COLORS[drv],
                   linewidths=0, label=f"{drv}  ({len(d)} laps)")
        cx, cy = float(np.median(d["umap_x"])), float(np.median(d["umap_y"]))
        ax.text(cx, cy, drv, ha="center", va="center", fontsize=12, fontweight="bold",
                color="white", bbox=dict(boxstyle="round,pad=0.25", fc=DRIVER_COLORS[drv],
                                         ec="none", alpha=0.9))
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")
    ax.set_title("1D-CNN lap embeddings (32-dim → UMAP 2D), final encoder")
    leg = ax.legend(loc="best", frameon=True, markerscale=3, fontsize=9)
    leg.get_frame().set_facecolor(BG)
    leg.get_frame().set_edgecolor(GRID)
    _save(fig, "results_umap_embeddings.png")


def feature_importance():
    fi = pd.read_csv(FEATURES_DIR / "all_races_feature_importance.csv")
    fi = fi.sort_values("importance")
    fig, ax = plt.subplots(figsize=(9, 5))
    colors = [ACCENT if i >= len(fi) - 3 else "#5a5a70" for i in range(len(fi))]
    ax.barh(fi["feature"], fi["importance"], color=colors, height=0.65)
    for y, v in enumerate(fi["importance"]):
        ax.text(v + 0.003, y, f"{v:.3f}", va="center", fontsize=9, color=MUTED)
    ax.set_xlabel("XGBoost gain importance")
    ax.set_title("Which style metrics identify a driver?")
    ax.spines[["top", "right"]].set_visible(False)
    _save(fig, "results_feature_importance.png")


def model_comparison():
    ce = pd.read_csv(FEATURES_DIR / "all_races_cnn_history.csv")
    sc = pd.read_csv(FEATURES_DIR / "all_races_contrastive_history.csv")
    ce_folds = pd.read_csv(FEATURES_DIR / "all_races_cnn_folds.csv")
    sc_folds = pd.read_csv(FEATURES_DIR / "all_races_contrastive_folds.csv")
    ce_val = ce.groupby("epoch")["val_acc"].mean()
    sc_val = sc.groupby("epoch")["val_knn_acc"].mean()
    oof = pd.read_csv(FEATURES_DIR / "all_races_oof_predictions.csv")
    xgb_cross = (oof["Driver"] == oof["oof_pred_crosscircuit"]).mean()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axes[0]
    ax.plot(ce_val.index, ce_val, color="#3b82f6", lw=2, label="CNN, cross-entropy (val acc)")
    ax.plot(sc_val.index, sc_val, color="#34d399", lw=2, label="CNN, SupCon (k-NN val acc)")
    ax.axhline(xgb_cross, color="#f97316", ls="--", lw=1.5, label=f"XGBoost cross-circuit ({xgb_cross:.1%})")
    ax.axhline(1 / 6, color=MUTED, ls=":", lw=1.2, label="Random (16.7%)")
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation accuracy")
    ax.set_title("Validation circuit accuracy, mean of 6 folds")
    ax.grid(True, color=GRID, lw=0.6)
    leg = ax.legend(loc="lower right", fontsize=9)
    leg.get_frame().set_facecolor(BG)
    leg.get_frame().set_edgecolor(GRID)

    ax = axes[1]
    labels = ["XGBoost\n9 features", "CNN\ncross-entropy", "CNN\nSupCon"]
    vals = [xgb_cross] + [np.average(f["test_acc"], weights=f["n_test"]) for f in (ce_folds, sc_folds)]
    bars = ax.bar(labels, vals, color=["#f97316", "#3b82f6", "#34d399"], width=0.6)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.1%}", ha="center",
                fontweight="bold", color=TEXT)
    ax.axhline(1 / 6, color=MUTED, ls=":", lw=1.2)
    ax.set_ylim(0, 1.1)
    ax.set_title("Accuracy on unseen circuits")
    ax.spines[["top", "right"]].set_visible(False)
    _save(fig, "results_model_comparison.png")


def car_vs_driver():
    pairs = pd.read_csv(FEATURES_DIR / "teammate_pairs.csv")
    cnn = pairs[pairs["model"] == "cnn"].groupby("pair")["balanced_acc"].agg(["mean", "min", "max"])
    xgb = pairs[pairs["model"] == "xgboost"].set_index("pair")["balanced_acc"]
    cnn = cnn.sort_values("mean", ascending=False)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), gridspec_kw={"wspace": 0.3})
    ax, x = axes[0], np.arange(len(cnn))
    ax.bar(x - 0.2, cnn["mean"], 0.38, color="#3b82f6", label="CNN (mean and range of 3 runs)",
           yerr=[cnn["mean"] - cnn["min"], cnn["max"] - cnn["mean"]], ecolor=TEXT, capsize=3)
    ax.bar(x + 0.2, xgb[cnn.index], 0.38, color="#f97316", label="XGBoost")
    ax.axhline(0.5, color=MUTED, ls=":", lw=1.2, label="Guessing")
    ax.set_xticks(x, cnn.index)
    ax.set_ylim(0, 1.18)
    ax.set_ylabel("Balanced accuracy, unseen circuits")
    ax.set_title("Telling teammates apart")
    leg = ax.legend(fontsize=9, loc="upper right", ncols=3)
    leg.get_frame().set_facecolor(BG)
    leg.get_frame().set_edgecolor(GRID)

    grid = pd.read_csv(FEATURES_DIR / "grid_predictions.csv")
    preds = [c for c in grid.columns if c.startswith("pred_")]
    teams = {"Himself": None, "Ferrari": ["LEC", "SAI"], "Mercedes": ["HAM", "RUS"], "Other": None}
    colors = {"Himself": "#34d399", "Ferrari": ACCENT, "Mercedes": "#5eead4", "Other": "#5a5a70"}
    labels = {"Himself": "Himself", "Ferrari": "A Ferrari driver", "Mercedes": "A Mercedes driver",
              "Other": "Someone else"}
    ax = axes[1]
    for y, (driver, new) in enumerate([("SAI", True), ("SAI", False), ("HAM", True), ("HAM", False)]):
        laps = grid[(grid["Driver"] == driver) & ((grid["Season"] == 2025) == new)]
        guess = laps[preds].stack()
        share = {"Himself": (guess == driver).mean()}
        for team in ("Ferrari", "Mercedes"):
            share[team] = (guess.isin(teams[team]) & (guess != driver)).mean()
        share["Other"] = 1 - sum(share.values())
        left = 0
        for name, v in share.items():
            ax.barh(y, v, left=left, color=colors[name], label=labels[name] if y == 0 else None)
            if v > 0.06:
                ax.text(left + v / 2, y, f"{v:.0%}", ha="center", va="center", color="#08080e",
                        fontweight="bold", fontsize=10)
            left += v
    ax.set_yticks(range(4), ["SAI 2025\n(Williams)", "SAI 2023-24\n(Ferrari)",
                             "HAM 2025\n(Ferrari)", "HAM 2023-24\n(Mercedes)"])
    ax.set_xlim(0, 1)
    ax.set_xlabel("Share of laps")
    ax.set_title("Who the CNN thinks is driving", pad=30)
    ax.legend(fontsize=9, ncols=4, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    _save(fig, "results_car_vs_driver.png")


def car_removal():
    summary = pd.read_csv(FEATURES_DIR / "car_removal_summary.csv").set_index(["measure", "method"])
    names = {"baseline": "Regular CNN", "dann_0.1": "Adversarial, 0.1", "dann": "Adversarial, 0.3",
             "dann_1.0": "Adversarial, 1.0", "centred": "Car-centred", "centred_dann": "Centred + adversarial"}
    y = np.arange(len(names))[::-1]
    fig, axes = plt.subplots(1, 3, figsize=(18, 4.8), gridspec_kw={"wspace": 0.16})
    for ax, measure, chance, color, title in [
        (axes[0], "team_probe", 0.1, "#f97316", "Team still readable (lower is better)"),
        (axes[1], None, 0.05, None, "Names the right driver (higher is better)"),
    ]:
        shown = [(measure, color, 0, None)] if measure else [
            ("known", "#3b82f6", 0.14, "2023-24"), ("moved", "#34d399", -0.14, "2025, new team")]
        for m, c, shift, label in shown:
            t = summary.loc[m].loc[list(names)]
            ax.errorbar(t["score"], y + shift, xerr=[t["score"] - t["low"], t["high"] - t["score"]],
                        fmt="o", color=c, ms=7, lw=2, label=label)
        ax.axvline(chance, color=MUTED, ls=":", lw=1.2)
        ax.set_xlim(0, 0.9)
        ax.set_ylim(-0.5, len(y) - 0.5)
        ax.set_yticks(y, list(names.values()) if measure else [""] * len(y))
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel("Share of laps, 95% interval")
        ax.set_title(title)
        ax.grid(True, axis="x", color=GRID, lw=0.6)
    axes[1].legend(fontsize=9, loc="lower right", frameon=False)

    drivers = pd.read_csv(FEATURES_DIR / "car_removal_drivers.csv").set_index(["measure", "method"])
    t = drivers.loc[("new_teammate_margin", "baseline")].sort_values(ascending=False)
    ax = axes[2]
    ax.bar(t.index, t, color="#3b82f6", width=0.6)
    for x, v in enumerate(t):
        ax.text(x, v + 0.02, f"{v:.2f}", ha="center", fontweight="bold", color=TEXT)
    ax.axhline(0.5, color=MUTED, ls=":", lw=1.2)
    ax.set_ylim(0, 1.1)
    ax.yaxis.tick_right()
    ax.set_title("Regular CNN, mover vs. new teammate (AUC)")
    for ax in axes:
        ax.spines[["top", "right", "left"]].set_visible(False)
    _save(fig, "results_car_removal.png")


def pretraining():
    t = pd.read_csv(FEATURES_DIR / "pretrain_summary.csv", dtype={"laps_per_race": str})
    models = {"cnn": ("CNN", "#3b82f6"), "transformer_pretrained": ("Transformer, pretrained", "#34d399"),
              "transformer": ("Transformer, from scratch", "#f97316")}
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for i, (model, (label, color)) in enumerate(models.items()):
        m = t[t["model"] == model].set_index("laps_per_race").loc[["2", "5", "all"]]
        x = np.arange(3) + (i - 1) * 0.26
        ax.bar(x, m["score"], 0.24, color=color, label=label, ecolor=TEXT, capsize=3,
               yerr=[m["score"] - m["low"], m["high"] - m["score"]])
    ax.axhline(0.05, color=MUTED, ls=":", lw=1.2, label="Guessing")
    ax.set_xticks(range(3), ["2", "5", "All"])
    ax.set_xlabel("Labelled laps per driver and race")
    ax.set_ylabel("Accuracy, unseen circuits")
    ax.set_title("Twenty drivers, 2023-24, with 95% intervals")
    ax.legend(fontsize=9, frameon=False, loc="upper left")
    ax.set_ylim(0, 0.95)
    ax.spines[["top", "right"]].set_visible(False)
    _save(fig, "results_pretraining.png")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Generating README figures...")
    confusion_matrices()
    umap_embedding()
    feature_importance()
    model_comparison()
    car_vs_driver()
    car_removal()
    pretraining()


if __name__ == "__main__":
    main()
