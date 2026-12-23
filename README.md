<div align="center">

# 🏎️ F1 Telemetry Lens

**Identifying Formula 1 drivers from raw telemetry alone: no lap times, no team labels, no circuit hints.**

[![Live Demo](https://img.shields.io/badge/Live_Demo-f1--telemetry--lens.streamlit.app-e10600?style=for-the-badge&logo=streamlit&logoColor=white)](https://f1-telemetry-lens.streamlit.app/)

![Python](https://img.shields.io/badge/Python-3.13-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.16-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-3.5-f97316?style=flat-square)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.10-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.69-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![FastF1](https://img.shields.io/badge/data-FastF1-a78bfa?style=flat-square)

<br>

<img src="outputs/figures/screenshot_dashboard_01.png" alt="F1 Telemetry Lens dashboard" width="100%">

</div>

---

## TL;DR

Do drivers have a signature in how they brake, use the throttle and shift gears? This project tests whether a model can learn one from raw telemetry, recognise the driver **on circuits it has never seen**, and tell the driver apart from the car.

- **Data:** 3,582 race laps · 6 drivers (VER, HAM, ALO, LEC, SAI, NOR) · 12 Grands Prix across the 2023 and 2024 seasons
- **Models:** an interpretable **XGBoost** baseline on 9 engineered features, a **1D-CNN** encoder trained on raw sequences, and a **Supervised Contrastive (SupCon)** variant. Also tested: adversarial car removal (DANN) and a self-supervised Transformer
- **Evaluation:** leave-one-circuit-out. Both seasons of the test circuit are removed from training, and the CNNs pick their checkpoint on a separate validation circuit
- **Product:** an interactive [Streamlit dashboard](https://f1-telemetry-lens.streamlit.app/) with a blind-identification challenge and a lap *sonifier* that turns telemetry into audio

| Model | Input | Same-circuit acc. | **Cross-circuit acc.** |
|---|---|:---:|:---:|
| Random baseline | – | 16.7% | 16.7% |
| XGBoost | 9 hand-crafted per-lap features | 85.3% | **44.7%** |
| 1D-CNN (cross-entropy) | Raw throttle / brake / speed / gear | – | **93.9%** |
| 1D-CNN (SupCon, k-NN probe) | Raw throttle / brake / speed / gear | – | **91.8%** |

> **Driver or car?** Mostly the car. When Hamilton and Sainz changed teams in 2025, a CNN trained on 2023–24 recognised them on only 5% of laps and usually named a driver from the team that built their new car or engine. It can still tell teammates apart 76–90% of the time, so there is a driver signal too. [Details below](#5-driver-or-car).

> **Can the car be removed?** Not with the standard fixes. Adversarial training and car-centred inputs hid part of the team but did not make drivers easier to recognise after a team change. [Details below](#6-trying-to-remove-the-car).

> **Correction.** Earlier versions of this README reported 61.2% (XGBoost), 94.2% (CNN) and 97.9% (SupCon). That split grouped laps by season and race, so a model tested on 2024 Monaco could have trained on 2023 Monaco. The CNN checkpoints were also chosen on the test races. The table above fixes both.

Methods, full results and design decisions are in [docs/DETAILS.md](docs/DETAILS.md).

---

## Dashboard

The app has six tabs with no sidebar, and each control sits next to the chart it changes. Headline metrics are **computed at load time from the pipeline outputs** rather than hardcoded, so they update whenever the models are retrained.

<table>
<tr>
<td width="50%" valign="top">
<b>Blind test</b>: draw a random lap and see whether the CNN or XGBoost identifies the driver. Each prediction is a true <b>out-of-fold</b> prediction, so the model never trained on that lap. An audit panel shows the exact feature vector and telemetry trace.
<br><br>
<img src="outputs/figures/screenshot_dashboard_02.png" alt="Blind identification">
</td>
<td width="50%" valign="top">
<b>Telemetry &amp; audio</b>: overlay any two drivers' throttle, brake, speed and gear traces. The sonifier maps RPM to pitch, throttle to volume and braking zones to percussion, so you can <i>hear</i> a smooth trail-braker next to a late braker.
<br><br>
<img src="outputs/figures/screenshot_dashboard_03.png" alt="Telemetry explorer">
</td>
</tr>
<tr>
<td colspan="2" valign="top">
<b>Model</b>: feature importances, CNN training curves, the gap between the two cross-validation schemes, and the known limitations.
<br><br>
<img src="outputs/figures/screenshot_dashboard_04.png" alt="Model analysis">
</td>
</tr>
</table>

**Corners** shows how well each corner identifies a driver. **Your lap** takes a CSV with speed, throttle, brake and gear, and finds the closest of the six drivers. It also says when the lap looks nothing like the F1 laps the model was trained on, which is likely for sim data.

---

## Results

All figures below are generated from the current 12-race artefacts by [`src/viz/make_figures.py`](src/viz/make_figures.py).

### 1. Hand-crafted features work, and the evaluation shows how much is track-specific

<img src="outputs/figures/results_confusion_matrix.png" alt="XGBoost confusion matrices" width="100%">

The same XGBoost model is evaluated two ways. With **stratified 5-fold** (laps from one race can appear in both train and validation) it reaches 85.3%. With **leave-one-circuit-out** it reaches 44.7%, still well above the 16.7% random baseline. The **41-point gap** shows that most of the hand-crafted signal is track-specific. ALO holds up best on unseen tracks (67% recall) and NOR worst (25%, more often predicted as VER). Monaco is the hardest circuit at 27%.

<table>
<tr>
<td width="55%"><img src="outputs/figures/results_feature_importance.png" alt="Feature importance"></td>
<td width="45%" valign="top">

**Most informative features**

| Feature | Driving-style signal |
|---|---|
| `throttle_brake_overlap` | Trail braking |
| `gear_change_freq` | Mechanical aggression |
| `brake_duration_ratio` | Braking share of the lap |
| `mean_corner_speed` | Minimum-speed commitment |
| `coasting_ratio` | Lifting before braking |

</td>
</tr>
</table>

### 2. A CNN learns a stronger fingerprint from raw sequences

<img src="outputs/figures/results_umap_embeddings.png" alt="UMAP of CNN embeddings" width="100%">

The CNN never sees engineered features. It receives four raw channels resampled to 750 timesteps and learns a **32-dimensional embedding per lap**. The plot shows the final encoder, which was trained on all of these laps, so it is an illustration and not a test. On circuits the encoder has not seen, the silhouette score averages **0.56**.

### 3. Accuracy on circuits the model has never seen

<img src="outputs/figures/results_model_comparison.png" alt="Model comparison" width="100%">

| Test circuit | CNN (cross-entropy) | CNN (SupCon) |
|---|:---:|:---:|
| Bahrain | 97.2% | 87.1% |
| Monaco | 93.5% | 98.4% |
| Monza | 86.7% | 78.4% |
| Silverstone | 87.1% | 87.1% |
| Singapore | 98.2% | 98.2% |
| Suzuka | 98.6% | 99.3% |
| **All laps** | **93.9%** | **91.8%** |

The **SupCon loss** pulls same-driver laps together and pushes other drivers' laps apart. It looked better than cross-entropy under the old split, but that advantage does not hold here. The two are close, results vary a lot by circuit, and each was trained with a single seed. Monza and Silverstone are the weak spots for both.

### 4. Some corners say more than others

[`corners.py`](src/features/corners.py) scores each corner alone. It uses the 150 metres either side of the apex, trains on one season and identifies the driver in the other. Guessing would score 16.7%.

| Corner | Distance into the lap | Accuracy |
|---|:---:|:---:|
| Suzuka, end of the esses | 1,569 m | 59% |
| Monza, Ascari | 3,912 m | 55% |
| Monaco, chicane after the tunnel | 2,079 m | 51% |
| Suzuka, hairpin | 2,896 m | 50% |
| Suzuka, Degner | 2,446 m | 48% |

Suzuka gives drivers away most: five of its six detected corners score 39% or more. This test uses the same circuit in both seasons, so its scores cannot be compared with the unseen-circuit results above. The Corners tab shows every circuit.

### 5. Driver or car?

<img src="outputs/figures/results_car_vs_driver.png" alt="Teammate and team-change tests" width="100%">

[`car_vs_driver.py`](src/models/car_vs_driver.py) runs two tests, always on circuits the model has not seen. They use telemetry from [OpenF1](https://openf1.org), which covers more drivers and 2025.

**Teammates, 2023–24.** Both drivers have the same car, so a model that only knew the car would score 50%.

| Pair | CNN, mean of 3 runs | Range | XGBoost |
|---|:---:|:---:|:---:|
| LEC / SAI | 89.5% | 83–95% | 70.2% |
| HAM / RUS | 89.2% | 86–92% | 67.5% |
| ALO / STR | 80.4% | 78–85% | 64.1% |
| NOR / PIA | 77.4% | 74–82% | 52.8% |
| VER / PER | 76.4% | 72–81% | 68.6% |

Some cars log full throttle as 99 and others as 100. Removing that difference left the results within a few points, so it is not what the CNN relies on.

**Changing teams.** A ten-driver CNN is trained on 2023–24 and tested on 2025.

| Drivers | 2023–24 | 2025 |
|---|:---:|:---:|
| Seven who stayed | 71% | 63% |
| HAM and SAI, who moved | 87% | **5%** |

In the Ferrari, Hamilton is taken for Sainz or Leclerc on 96% of laps. In the Williams, which has a Mercedes engine, Sainz is taken for Hamilton or Russell on 81%.

So the CNN learns the car first and the driver second. The accuracies at the top of this page measure how well it recognises a driver **in a particular car**, and the fingerprint does not follow a driver to a new team.

### 6. Trying to remove the car

<img src="outputs/figures/results_car_removal.png" alt="Car removal results" width="100%">

[`car_removal.py`](src/models/car_removal.py) trains the same small CNN in several ways on all 20 regular drivers of 2023–24, then tests it on five who had a new team in 2025: HAM, SAI, OCO, HUL and TSU. Each version is trained five times and always tested on unseen circuits.

- **Adversarial (DANN):** a second output guesses the team, and gradient reversal trains the network to defeat it. The number is how strongly.
- **Car-centred:** subtracts the average lap of both drivers in the same car and race.

| Version | Team still readable | Right driver, 2023–24 | Right driver, new team | Change for new team |
|---|:---:|:---:|:---:|:---:|
| Regular CNN | 78% | 62.9% | 20.2% | – |
| Adversarial, 0.1 | 78% | 64.6% | 20.2% | +0.1 (−4.2 to +4.2) |
| Adversarial, 0.3 | 76% | 60.2% | 20.1% | 0.0 (−4.3 to +4.0) |
| Adversarial, 1.0 | 59% | 31.8% | 24.1% | +3.9 (−8.7 to +16.4) |
| Car-centred | 42% | 39.2% | 17.8% | −2.4 (−13.6 to +8.3) |
| Centred + adversarial | 43% | 43.0% | 17.0% | −3.2 (−13.8 to +7.1) |
| XGBoost | – | 17.1% | 16.4% | −3.8 (−20.8 to +13.9) |

Guessing scores 5% for drivers and 10% for teams. Brackets are 95% intervals.

**No version is clearly better than the regular CNN after a team change.** The ones that hide the most of the car also lose the most accuracy on 2023–24. That is expected when almost every driver had one team: there is little in the data to say which part of a lap is the driver.

**Some drivers may carry over.** Naming one of 20 drivers is a hard test when the car points to someone else. An easier question is whether the model can tell a driver from the new teammate in the same car, after subtracting its score for the old teammate so that the old car cancels out. The regular CNN can for SAI, TSU and HAM (AUC 0.87–0.95, guessing is 0.5) but not for HUL and OCO (0.56 and 0.49). But the three high scores are also the three where the new teammate was in the training data, so the model may be recognising the teammate instead. This check was added after seeing the first results and covers five drivers, so it is a lead and not a conclusion.

### 7. Does self-supervised pretraining help?

<img src="outputs/figures/results_pretraining.png" alt="Pretraining results" width="75%">

[`pretrain.py`](src/models/pretrain.py) trains a small Transformer to fill in hidden parts of laps without driver labels, then fine-tunes it to name one of 20 drivers from few or many labelled laps. Three runs, unseen circuits.

| Labelled laps per driver and race | CNN | Transformer, pretrained | Transformer, from scratch | Gain from pretraining |
|---|:---:|:---:|:---:|:---:|
| 2 | 46.5% (40–52) | 16.8% (13–21) | 15.5% (12–19) | +1.2 (−2.9 to +5.2) |
| 5 | 57.0% (52–62) | 20.5% (16–25) | 18.0% (13–23) | +2.5 (−2.9 to +7.8) |
| All | 61.7% (57–66) | 23.9% (20–28) | 25.1% (20–30) | −1.2 (−5.9 to +3.3) |

**The CNN wins by a wide margin at every size, and pretraining makes no measurable difference.** With two labelled laps per driver and race, the CNN already beats the Transformer trained on all of them. This is one Transformer design with untuned settings, on about 10,000 laps, so it says little about Transformers in general.

---

## How it works

```mermaid
flowchart LR
    A[FastF1 API<br/>12 races × 6 drivers] --> B[fetch_telemetry.py<br/>per-lap parquet,<br/>outlier laps filtered]
    B --> C[engineer.py<br/>9 style features]
    B --> D[Raw sequences<br/>4 ch × 750 steps]
    C --> E[XGBoost<br/>stratified + leave-one-circuit-out]
    D --> F[1D-CNN encoder<br/>cross-entropy]
    D --> G[1D-CNN encoder<br/>SupCon loss]
    F --> H[32-dim embeddings<br/>→ UMAP]
    G --> H
    E --> I[Streamlit dashboard]
    H --> I
```

**CNN encoder** (~40K parameters, intentionally small for about 3.6K laps):

```
(batch, 4, 750)
 → Conv1d(4→32,  k=7) · BN · ReLU · MaxPool
 → Conv1d(32→64, k=5) · BN · ReLU · MaxPool
 → Conv1d(64→128,k=3) · BN · ReLU · AdaptiveAvgPool
 → Linear(128→32)        ← lap embedding
 → Linear(32→6)          ← classifier head (cross-entropy variant only)
```

<details>
<summary><b>The 9 engineered features</b></summary>

| Feature | Definition | Style signal |
|---|---|---|
| `brake_duration_ratio` | Fraction of lap with brake pressed | Heavy vs. light braker |
| `throttle_smoothness` | Mean absolute diff between consecutive throttle samples | Smooth vs. aggressive pedal |
| `full_throttle_ratio` | Fraction of lap at ≥ 98% throttle | Time flat-out |
| `coasting_ratio` | Brake = 0 and throttle < 10% | Lifting early before corners |
| `gear_change_freq` | Gear shifts per 100 samples | Mechanical aggression |
| `speed_at_throttle_lift` | Mean speed at sharp throttle drops | Late braking |
| `mean_corner_speed` | Mean speed when gear ≤ 4 | Corner-speed commitment |
| `speed_variance` | Std. dev. of speed across the lap | Speed differentials |
| `throttle_brake_overlap` | Throttle > 10% and brake on | Trail braking |

</details>

---

## Limitations & honest caveats

- **The car dominates.** RPM was removed because it mostly reflects the power unit (an early CNN reached 99.4% with it), but `Speed` and `nGear` still carry the car. The [2025 test](#5-driver-or-car) shows how much. Only five drivers changed teams, and regulations and car development also shift between seasons.
- **Small number of classes.** Six drivers on four teams, with LEC/SAI as the only teammate pair, make the identification task easier than real-world use.
- **Six circuits, and a single seed for the main table.** Accuracy ranges from 87% to 99% depending on the test circuit, so small differences between models should not be over-read.

## Roadmap

- [x] **Teammate study:** five pairs in the same car
- [x] **Leave-one-circuit-out test split** for the CNNs, separate from checkpoint selection
- [x] **Cross-team stability:** HAM and SAI in 2025
- [x] **Remove the car:** adversarial training and car-centred inputs, tested on five drivers with a new team. Neither worked
- [x] **Self-supervised pretraining:** a masked Transformer compared with the CNN. The CNN is far better
- [ ] **More team changes:** add seasons where drivers switched cars, so that driver and car can be separated
- [x] **Corner-level fingerprints:** which corners reveal the most about a driver
- [ ] **Anomaly detection:** flag laps that are out of distribution for a driver (damage, tyre drop-off, safety car)

---

## Quickstart

```bash
git clone https://github.com/NifraWahaj/f1-telemetry-lens.git
cd f1-telemetry-lens
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

streamlit run app/streamlit_app.py      # dashboard runs on the committed artefacts
```

<details>
<summary><b>Reproduce the full pipeline</b></summary>

Drivers and races are set in [`config.yaml`](config.yaml). Any FastF1-supported driver and season from 2018 onward works, and every stage loops over the full race list. The F1 timing feed now asks for an F1 account, so to download new races set `F1_USERNAME` and `F1_PASSWORD` as described in the FastF1 docs.

```bash
python src/data/fetch_telemetry.py        # only to rebuild data/processed, which is already in the repo
python src/features/engineer.py           # per-lap style features
python src/models/baseline.py             # XGBoost: stratified + leave-one-circuit-out
python src/models/cnn_encoder.py          # 1D-CNN (cross-entropy): 6 folds, final encoder, UMAP
python src/models/contrastive_encoder.py  # 1D-CNN (SupCon) variant
python src/features/corners.py            # score each corner on its own
python src/data/fetch_openf1.py           # teammates and 2025, about 45 min, no account needed
python src/models/car_vs_driver.py pairs  # teammate test
python src/models/car_vs_driver.py grid   # team-change test
python src/models/car_removal.py          # 7 versions x 5 seeds, best on a GPU (about 40 min)
python src/models/car_removal_results.py  # scores and confidence intervals
python src/models/pretrain.py             # Transformer pretraining, best on a GPU (about 100 min)
python src/models/pretrain_results.py     # scores and confidence intervals
python src/viz/make_figures.py            # regenerate README figures
pytest tests                              # split and resampling checks (pip install -r requirements-dev.txt)
```

Exploratory analysis lives in [`notebooks/`](notebooks/) (data exploration → features → baseline + SHAP → embeddings).

</details>

## Project structure

```
f1-telemetry-lens/
├── app/streamlit_app.py          # dashboard, blind test, sonifier
├── app/lap_upload.py             # reads an uploaded lap and matches it to a driver
├── src/
│   ├── data/fetch_telemetry.py   # FastF1 ingestion, lap filtering, parquet cache
│   ├── data/fetch_openf1.py      # OpenF1 download for the car vs. driver tests
│   ├── features/engineer.py      # 9 driving-style features
│   ├── features/corners.py       # how well each corner identifies a driver
│   ├── models/
│   │   ├── baseline.py           # XGBoost + dual CV scheme
│   │   ├── splits.py             # leave-one-circuit-out folds
│   │   ├── cnn_encoder.py        # 1D-CNN, cross-entropy
│   │   ├── car_vs_driver.py      # teammate and team-change tests
│   │   ├── car_removal.py        # adversarial and car-centred training
│   │   ├── pretrain.py           # masked Transformer pretraining
│   │   └── contrastive_encoder.py# 1D-CNN, SupCon loss
│   └── viz/make_figures.py       # README figures from saved artefacts
├── docs/DETAILS.md               # methods, full results, design decisions
├── tests/                        # feature, split and resampling tests
├── notebooks/                    # EDA and analysis
├── data/features/                # features, OOF predictions, embeddings, UMAP coords
├── outputs/{models,figures}/     # trained models and figures
└── config.yaml                   # races, drivers, channels, seed
```

## Tech stack

**ML:** PyTorch · XGBoost · scikit-learn · SHAP · UMAP  **Data:** FastF1 · OpenF1 · pandas · NumPy · PyArrow  **App:** Streamlit · Plotly · NumPy audio synthesis

---

<div align="center">
<sub>Telemetry from official F1 timing feeds via <a href="https://github.com/theOehrly/Fast-F1">FastF1</a>. This is an unofficial project and is not affiliated with Formula 1.</sub>
<br>
<sub>Built by <a href="https://github.com/NifraWahaj">Nifra Wahaj</a></sub>
</div>
