# Technical details

The [README](../README.md) covers the findings and the main reasons behind them. This file covers how everything was done: data, models, evaluation, full results, design decisions and known problems.

**Contents**

1. [Data](#1-data)
2. [Preprocessing](#2-preprocessing)
3. [Engineered features](#3-engineered-features)
4. [Models](#4-models)
5. [Evaluation](#5-evaluation)
6. [Full results](#6-full-results)
7. [Corner analysis](#7-corner-analysis)
8. [Driver or car](#8-driver-or-car)
9. [Dashboard internals](#9-dashboard-internals)
10. [Design decisions](#10-design-decisions)
11. [Corrections](#11-corrections)
12. [Limitations](#12-limitations)
13. [Reproducing the results](#13-reproducing-the-results)

---

## 1. Data

### Main dataset (FastF1)

Race telemetry for VER, HAM, ALO, LEC, SAI and NOR at six circuits in 2023 and 2024. A lap is kept if it passes FastF1's `pick_quicklaps(1.07)`, meaning its time is within 107% of that driver's fastest lap in the race. This removes in-laps, out-laps and most safety car laps.

Laps per race, all six drivers together:

| Circuit | 2023 | 2024 | Total |
|---|:---:|:---:|:---:|
| Bahrain | 295 | 323 | 618 |
| Monaco | 295 | 378 | 673 |
| Monza | 295 | 293 | 588 |
| Silverstone | 267 | 198 | 465 |
| Singapore | 326 | 355 | 681 |
| Suzuka | 273 | 284 | 557 |
| **Total** | **1,751** | **1,831** | **3,582** |

Classes are close to balanced, from 586 laps (HAM) to 606 (NOR), so plain accuracy is a fair metric for the six-driver task.

The files in `data/processed/<season>_<race>/<driver>.parquet` hold 2.49 million rows. Each row is one telemetry sample with `Brake` (0 or 1), `Throttle`, `Speed`, `nGear`, `RPM`, `SessionTime`, and lap metadata. A lap has 559 to 804 samples, with a median of 717.

### Extra dataset (OpenF1)

The teammate and team-change tests need drivers and a season that are not in the main dataset. The F1 timing feed used by FastF1 now needs an account, so [`fetch_openf1.py`](../src/data/fetch_openf1.py) downloads this data from [OpenF1](https://openf1.org) instead.

- Ten drivers: the original six plus PER, RUS, PIA and STR
- The same six circuits in 2023, 2024 and 2025
- 8,150 laps: 2,754 in 2023, 2,980 in 2024 and 2,416 in 2025. PER has no 2025 laps

A lap is kept if it is timed, is not an out-lap, and is within 107% of the driver's best lap. It is dropped if the feed has fewer than 2.5 samples per second. The rest is placed on an even 5 Hz grid, because the feed is irregular and the pattern of gaps could otherwise identify a session. Speed, throttle and RPM are interpolated. Brake and gear take the nearest sample.

These files are not in the repo. The download takes about 45 minutes because requests are spaced 2.1 seconds apart to stay under the free limit.

The car-removal and pretraining experiments (sections 9 and 10) use a larger download: 22 drivers and 14,569 laps. It adds GAS, OCO, HUL, MAG, TSU, RIC, ALB, SAR, BOT and ZHO, plus BEA and BOR in 2025. Values are rounded to one decimal.

The two datasets are never mixed in one model.

---

## 2. Preprocessing

The CNN takes each lap as a `4 × 750` array. The channels are throttle, brake, speed and gear.

**Length.** Every lap is resampled to 750 steps, so step 0 is the start of the lap and step 749 is the end. Throttle and speed use linear interpolation. Brake and gear take the nearest sample, because a gear of 3.5 does not exist.

**Scaling.** Each channel is mapped to 0–1 with fixed ranges: throttle 0–104, brake 0–1, speed 0–359, gear 1–8. The ranges are constants so that a single uploaded lap is scaled the same way as the training data.

**RPM is left out.** It mostly reflects the power unit. An early CNN that used it reached 99.4%.

Laps with fewer than 50 samples are skipped. None of the current laps are that short.

---

## 3. Engineered features

XGBoost sees nine numbers per lap, computed in [`engineer.py`](../src/features/engineer.py) on the original samples, not the resampled ones.

| Feature | Exact definition | Importance |
|---|---|:---:|
| `throttle_brake_overlap` | Share of samples with throttle > 10 and brake on | 0.235 |
| `gear_change_freq` | Gear changes per 100 samples | 0.159 |
| `mean_corner_speed` | Mean speed while in gear 4 or lower | 0.111 |
| `brake_duration_ratio` | Share of samples with the brake on | 0.111 |
| `coasting_ratio` | Share of samples with brake off and throttle < 10 | 0.106 |
| `throttle_smoothness` | Mean absolute change between throttle samples | 0.087 |
| `full_throttle_ratio` | Share of samples with throttle ≥ 98 | 0.083 |
| `speed_variance` | Standard deviation of speed | 0.065 |
| `speed_at_throttle_lift` | Mean speed when throttle goes from > 80 to < 20 in one sample | 0.044 |

Importance comes from the final XGBoost model, which is fitted on all laps. It shows what the model uses, not what defines a driver's style.

---

## 4. Models

### XGBoost

200 trees, depth 4, learning rate 0.05, 80% row and column subsampling, seed 42. The settings were not tuned.

### CNN with cross-entropy

[`cnn_encoder.py`](../src/models/cnn_encoder.py), 40,710 parameters.

| Layer | Output |
|---|---|
| Conv1d 4→32, kernel 7, BatchNorm, ReLU, MaxPool 2 | 32 × 375 |
| Conv1d 32→64, kernel 5, BatchNorm, ReLU, MaxPool 2 | 64 × 187 |
| Conv1d 64→128, kernel 3, BatchNorm, ReLU, average pool | 128 |
| Linear 128→32, ReLU | 32 (the lap embedding) |
| Linear 32→6 | driver scores |

Average pooling over the whole lap means the classifier knows which patterns occurred and how often, but not where on the lap they were.

Training uses Adam (learning rate 1e-3, weight decay 1e-4), batches of 32, 30 epochs, and halves the learning rate after more than five epochs without improvement in validation loss.

### CNN with supervised contrastive loss

[`contrastive_encoder.py`](../src/models/contrastive_encoder.py) uses the same convolution layers with no classifier, 40,512 parameters. The 32 outputs are scaled to unit length and trained with the SupCon loss ([Khosla et al., 2020](https://arxiv.org/abs/2004.11362)) at temperature 0.1.

Each batch has eight laps from each of the six drivers, because the loss needs several laps per driver to compare. Drivers are predicted with a 5-nearest-neighbour vote (cosine distance) among the training laps.

### Final models

The saved CNNs are trained on all 3,582 laps for the median best epoch across the folds. No accuracy is reported for them, because there are no laps left to test on. They are used for the UMAP plot and the lap upload tab.

---

## 5. Evaluation

**Leave-one-circuit-out.** Each fold holds out one circuit, both seasons. After six folds, every lap has one prediction from a model that never saw its circuit. The reported accuracy is over all 3,582 of those predictions.

**Separate validation circuit.** The CNNs need data for choosing the best epoch. Each fold uses a second held-out circuit for that, so the test circuit is scored only once. The CNNs therefore train on four circuits and XGBoost on five.

| Test | Validation | Training |
|---|---|---|
| Bahrain | Monaco | the other four |
| Monaco | Monza | the other four |
| Monza | Silverstone | the other four |
| Silverstone | Singapore | the other four |
| Singapore | Suzuka | the other four |
| Suzuka | Bahrain | the other four |

**Same-circuit score.** XGBoost is also run with stratified 5-fold, where laps from one race can be in both training and test. The gap between the two scores shows how much depends on knowing the track.

**Balanced accuracy** (the mean of each driver's recall) is used for teammate pairs and corners, where lap counts are less even.

**Silhouette score** measures how well test-circuit embeddings group by driver, from -1 to 1. It uses Euclidean distance for the cross-entropy CNN and cosine for SupCon, so the two values should not be compared directly. Averages are weighted by laps.

---

## 6. Full results

### By circuit

| Test circuit | Laps | XGBoost | CNN | SupCon |
|---|:---:|:---:|:---:|:---:|
| Bahrain | 618 | 45.6% | 97.2% | 87.1% |
| Monaco | 673 | 27.3% | 93.5% | 98.4% |
| Monza | 588 | 39.6% | 86.7% | 78.4% |
| Silverstone | 465 | 45.8% | 87.1% | 87.1% |
| Singapore | 681 | 51.4% | 98.2% | 98.2% |
| Suzuka | 557 | 60.7% | 98.6% | 99.3% |
| **All laps** | **3,582** | **44.7%** | **93.9%** | **91.8%** |

### By driver

Share of each driver's laps that were identified correctly, on unseen circuits.

| Driver | XGBoost | CNN | SupCon |
|---|:---:|:---:|:---:|
| ALO | 67.3% | 92.2% | 90.4% |
| HAM | 42.7% | 87.9% | 93.3% |
| LEC | 42.7% | 97.3% | 92.6% |
| NOR | 25.1% | 97.2% | 92.9% |
| SAI | 41.5% | 93.9% | 96.0% |
| VER | 48.9% | 94.8% | 85.4% |

### CNN confusion matrix, unseen circuits

Rows are the real driver, columns the prediction.

| | ALO | HAM | LEC | NOR | SAI | VER |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **ALO** | 556 | 3 | 0 | 43 | 0 | 1 |
| **HAM** | 18 | 515 | 15 | 3 | 21 | 14 |
| **LEC** | 0 | 0 | 577 | 4 | 12 | 0 |
| **NOR** | 14 | 1 | 0 | 589 | 0 | 2 |
| **SAI** | 0 | 1 | 27 | 0 | 566 | 9 |
| **VER** | 0 | 0 | 0 | 31 | 0 | 560 |

SupCon makes different mistakes. Its two largest are VER taken for SAI (77 laps) and ALO taken for HAM (58 laps).

### Fold details

| Test circuit | CNN best epoch | CNN val. | CNN silhouette | SupCon best epoch | SupCon val. | SupCon silhouette |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| Bahrain | 15 | 97.0% | 0.61 | 6 | 85.3% | 0.75 |
| Monaco | 18 | 98.1% | 0.58 | 15 | 97.8% | 0.77 |
| Monza | 25 | 88.6% | 0.48 | 28 | 94.6% | 0.63 |
| Silverstone | 27 | 99.6% | 0.38 | 23 | 99.9% | 0.53 |
| Singapore | 26 | 99.8% | 0.64 | 18 | 100.0% | 0.83 |
| Suzuka | 22 | 99.0% | 0.63 | 22 | 99.4% | 0.86 |
| **Average** | | | **0.56** | | | **0.74** |

Validation scores are higher than test scores on average, because the epoch was chosen to maximise them.

### Side experiments

These were quick checks made before the final code was written. They are single runs with a simpler training loop, no validation circuit, and scripts that are not in the repo. Treat them as background, not as results.

| Question | Setup | Accuracy |
|---|---|:---:|
| Does resampling help? | Cut or padded to 750 | 93.4% |
| | Resampled to 750 | 96.6% |
| Which channels matter? | All four | 93.7% |
| | Speed and gear only | 82.2% |
| | Throttle and brake only, full throttle evened out | 60.7% |
| Does the 99 vs. 100 throttle reading matter? | Full throttle evened out | 93.6% |

The channel and throttle rows used a shorter training run, so they compare with the 93.7% row and not with the first two. Speed and gear carry more than the pedals do, which fits the finding that the model relies on the car.

---

## 7. Corner analysis

[`corners.py`](../src/features/corners.py) scores each corner alone.

1. Each lap is converted from time to distance by integrating speed, then placed on 1,000 points.
2. Corners are the speed minima on the circuit's median lap. A dip counts if it is at least 25 km/h deep and 60 m from the next one. This finds 48 corners.
3. Ten values describe the 150 m either side of the apex: minimum, entry and exit speed, position of the slowest point, braking point, share of braking, distance to full throttle, mean throttle, lowest gear, and pedal overlap.
4. A random forest (300 trees) trains on one season and predicts the driver in the other. The score is the mean of both directions.

| Circuit | Corners found | Mean accuracy | Best corner |
|---|:---:|:---:|:---:|
| Suzuka | 6 | 46.7% | 59.0% at 1,569 m |
| Monaco | 10 | 37.8% | 51.1% at 2,079 m |
| Silverstone | 7 | 36.0% | 40.5% at 2,168 m |
| Monza | 6 | 33.4% | 55.2% at 3,912 m |
| Bahrain | 8 | 33.1% | 41.5% at 2,697 m |
| Singapore | 11 | 30.0% | 35.5% at 560 m |

Guessing scores 16.7%, and every corner beats it. The per-driver scores are in [`corner_scores.csv`](../data/features/corner_scores.csv).

- Corner numbers here are in order of detection and do not match official turn numbers. Fast corners taken with little loss of speed are not detected.
- Distance comes from integrated speed, so positions are approximate.
- The circuit is the same in training and test, so these scores are not comparable with section 6.
- The car affects these scores too. A corner that separates drivers may be separating their cars.

---

## 8. Driver or car

Both tests are in [`car_vs_driver.py`](../src/models/car_vs_driver.py), use the OpenF1 data, and always test on unseen circuits.

### Teammates

One model per pair, 2023–24. Guessing scores 50%. The CNN is trained with three seeds.

| Pair | Laps | CNN seeds 0 / 1 / 2 | CNN mean | Throttle evened out (seed 0) | XGBoost |
|---|:---:|:---:|:---:|:---:|:---:|
| LEC / SAI | 1,194 | 95.1 / 82.6 / 90.8 | 89.5% | 92.9% | 70.2% |
| HAM / RUS | 1,180 | 92.1 / 86.4 / 89.1 | 89.2% | 86.9% | 67.5% |
| ALO / STR | 1,109 | 79.1 / 77.6 / 84.6 | 80.4% | 78.0% | 64.1% |
| NOR / PIA | 1,174 | 76.0 / 82.1 / 74.1 | 77.4% | 77.6% | 52.8% |
| VER / PER | 1,077 | 72.2 / 80.9 / 76.2 | 76.4% | 78.1% | 68.6% |

Seeds differ by up to 13 points, so the order of the pairs is not reliable.

"Throttle evened out" sets readings near full throttle to 100 and near zero to 0. Some cars log full throttle as 99 and others as 100, which could identify a car without any driving style. The scores moved in both directions by at most 6 points, about the same as changing the seed.

Teammates share a car, but not a setup, engineer or strategy. Those differences are still part of what this test measures.

### Changing teams

One ten-driver CNN trained on 2023–24 only, including the laps used to choose the epoch, and tested on 2025 at circuits it has not seen. Guessing scores 10%. Values are the mean of three seeds. "Right team" means the prediction was the driver or their 2023–24 teammate.

| Drivers | Season | Right driver | Right 2023–24 team |
|---|---|:---:|:---:|
| Seven who stayed (VER, RUS, LEC, NOR, PIA, ALO, STR) | 2025 | 62.7% | 82.3% |
| HAM and SAI | 2023–24 | 87.3% | 92.1% |
| HAM and SAI | 2025 | 4.9% | 5.1% |

By driver:

| Driver | 2023–24 | 2025 | Most common wrong answer in 2025 |
|---|:---:|:---:|---|
| NOR | 78.1% | 89.6% | PIA (5%) |
| LEC | 94.8% | 83.0% | SAI (13%) |
| RUS | 62.2% | 62.6% | HAM (11%) |
| ALO | 79.1% | 60.1% | STR (18%) |
| VER | 66.3% | 51.0% | PER (45%) |
| STR | 48.1% | 48.1% | ALO (22%) |
| PIA | 61.6% | 43.2% | NOR (22%) |
| SAI | 93.9% | 7.8% | HAM (67%) |
| HAM | 80.5% | 2.4% | SAI (74%) |

For every driver who stayed, the most common mistake is their 2023–24 teammate. For the two who moved, it is a driver from the team that built the new car or its engine. Sainz's Williams has a Mercedes engine.

The drop for HAM and SAI cannot be put down to 2025 cars simply being different, because the seven who stayed also had new cars and fell by only 8 points. It is still only two drivers.

---

## 9. Removing the car

[`car_removal.py`](../src/models/car_removal.py) trains, [`car_removal_results.py`](../src/models/car_removal_results.py) scores.

### Setup

- **Training data:** the 20 regular drivers of 2023–24. No 2025 laps are used for training or for choosing the epoch.
- **Test:** 2025 laps at an unseen circuit. HAM (Ferrari), SAI (Williams), OCO (Haas), HUL (Sauber) and TSU (Red Bull) had a new team. HUL has no laps for Monza 2025.
- **Model:** the CNN from section 4 in every version, so differences come from the method. 15 epochs, batches of 64, Adam with a one-cycle schedule. The epoch with the lowest driver loss on the validation circuit is kept.
- **Seeds:** five for each version. XGBoost has one.

| Version | Driver loss | Input | Adversary weight |
|---|---|---|:---:|
| Regular CNN | all 20 drivers | lap | 0 |
| Adversarial | all 20 drivers | lap | 0.1, 0.3 or 1.0 |
| Car-centred | all 20 drivers | lap minus the car's average lap in that race | 0 |
| Centred + adversarial | all 20 drivers | centred | 0.3 |
| Teammates only | the two teammates | lap | 0.3 |

The adversary is a small network that predicts the team from the lap embedding, behind a gradient reversal layer ([Ganin et al., 2016](https://arxiv.org/abs/1505.07818)). Its weight is phased in during training, and epochs from the first half are not eligible as the final model. Centring gives both drivers of a car equal weight.

### Measures

- **Team probe:** a logistic regression trained on the frozen embeddings to name the team, tested on unseen circuits. Guessing scores 10%.
- **Old teammate:** share of 2023–24 laps where the driver scores higher than the teammate. Guessing scores 50%.
- **New teammate:** within each 2025 race, how well the driver's own score separates their laps from those of the new teammate (AUC). Guessing scores 0.5.
- **New teammate, margin:** the same, using the driver's score minus the score of the old teammate. A model that only knows the old car gives both the same score, so this is the stricter test.

Intervals are 95% bootstrap intervals over 5,000 draws. They resample driver-race groups and seeds, because laps from one race are alike. They do not cover the choice of drivers: five who moved is a small sample, and the real uncertainty is larger.

### Results

| Version | Team probe | 2023–24 | 2025, same team | 2025, new team |
|---|:---:|:---:|:---:|:---:|
| Regular CNN | 78.0% (74–82) | 62.9% (57–68) | 47.1% (37–57) | 20.2% (9–34) |
| Adversarial, 0.1 | 78.3% (75–82) | 64.6% (60–69) | 48.2% (39–58) | 20.2% (9–34) |
| Adversarial, 0.3 | 75.6% (72–79) | 60.2% (55–65) | 44.1% (34–54) | 20.1% (9–33) |
| Adversarial, 1.0 | 59.3% (55–64) | 31.8% (28–36) | 26.2% (18–35) | 24.1% (14–36) |
| Car-centred | 42.4% (37–47) | 39.2% (34–44) | 26.8% (19–35) | 17.8% (11–26) |
| Centred + adversarial | 43.2% (39–48) | 43.0% (38–48) | 25.9% (18–34) | 17.0% (10–24) |
| Teammates only | 38.3% (33–44) | 8.5% (7–11) | 6.5% (3–11) | 13.8% (7–22) |
| XGBoost | – | 17.1% (14–21) | 12.4% (7–19) | 16.4% (6–28) |

| Version | Old teammate | New teammate | New teammate, margin |
|---|:---:|:---:|:---:|
| Regular CNN | 82.5% (79–86) | 0.84 (0.77–0.90) | 0.77 (0.66–0.86) |
| Adversarial, 0.1 | 83.5% (80–87) | 0.84 (0.77–0.90) | 0.77 (0.67–0.86) |
| Adversarial, 0.3 | 83.8% (80–87) | 0.85 (0.78–0.91) | 0.79 (0.70–0.88) |
| Adversarial, 1.0 | 79.7% (75–84) | 0.86 (0.80–0.91) | 0.78 (0.70–0.85) |
| Car-centred | 83.6% (81–86) | 0.78 (0.70–0.85) | 0.76 (0.66–0.86) |
| Centred + adversarial | 85.7% (83–88) | 0.75 (0.68–0.82) | 0.78 (0.69–0.86) |
| Teammates only | 78.0% (74–82) | 0.70 (0.62–0.78) | 0.71 (0.63–0.79) |
| XGBoost | 66.0% (61–71) | 0.67 (0.59–0.75) | 0.69 (0.62–0.75) |

Difference from the regular CNN, in points:

| Version | 2025, new team | New teammate, margin |
|---|:---:|:---:|
| Adversarial, 0.1 | +0.1 (−4.2 to +4.2) | +0.8 (−1.8 to +4.1) |
| Adversarial, 0.3 | −0.0 (−4.3 to +4.0) | +2.6 (−0.2 to +6.1) |
| Adversarial, 1.0 | +3.9 (−8.7 to +16.4) | +1.3 (−4.7 to +8.2) |
| Car-centred | −2.4 (−13.6 to +8.3) | −0.2 (−10.4 to +9.3) |
| Centred + adversarial | −3.2 (−13.8 to +7.1) | +1.2 (−7.9 to +10.5) |
| Teammates only | −6.4 (−17.9 to +4.0) | −5.4 (−12.1 to +1.7) |
| XGBoost | −3.8 (−20.8 to +13.9) | −8.0 (−19.2 to +4.1) |

"Teammates only" is not trained to compare drivers from different teams, so its 20-driver accuracy means little. Its teammate scores are the ones to read, and they are lower than those of the regular CNN.

New-teammate margin by driver:

| Version | HAM vs. LEC | SAI vs. ALB | TSU vs. VER | OCO vs. BEA | HUL vs. BOR |
|---|:---:|:---:|:---:|:---:|:---:|
| Regular CNN | 0.87 | 0.95 | 0.93 | 0.49 | 0.56 |
| Adversarial, 0.1 | 0.87 | 0.95 | 0.93 | 0.51 | 0.58 |
| Adversarial, 0.3 | 0.87 | 0.96 | 0.94 | 0.56 | 0.61 |
| Adversarial, 1.0 | 0.85 | 0.89 | 0.87 | 0.68 | 0.58 |
| Car-centred | 0.96 | 0.94 | 0.80 | 0.75 | 0.30 |
| Centred + adversarial | 0.92 | 0.93 | 0.80 | 0.76 | 0.42 |
| Teammates only | 0.85 | 0.85 | 0.81 | 0.41 | 0.64 |
| XGBoost | 0.62 | 0.76 | 0.57 | 0.91 | 0.55 |

### Reading the results

- Every interval for the new-team difference includes zero, so no version is shown to help. The intervals are wide enough that a moderate gain or loss cannot be ruled out.
- A strong adversary or centring does remove team information, at the cost of accuracy on known drivers. Almost every driver had one team in 2023–24, so removing the team also removes much of what identifies the driver.
- The new-team accuracy of the regular CNN comes almost entirely from OCO (56%), HUL (32%) and TSU (12%). HAM and SAI are at 0.3%.
- Those two views disagree. OCO is often named correctly, but on the margin test the model cannot separate OCO from BEA, so the hits probably come from the new car looking like the old one. HAM and SAI are almost never named, but their laps lean clearly towards them when the car is held fixed.
- The margin test was added after the first results were seen. In three of the five pairs the new teammate (LEC, ALB, VER) was also a training driver, and those are the three with high scores. BEA and BOR were never trained on. Part of the signal may therefore be the model recognising the teammate.
- Teammates can differ in setup, tyres and traffic, which these tests do not control for.

---

## 10. Self-supervised pretraining

[`pretrain.py`](../src/models/pretrain.py) trains, [`pretrain_results.py`](../src/models/pretrain_results.py) scores.

### Setup

- **Data:** the 20 regular drivers of 2023–24, 10,319 laps. The test circuit is left out of pretraining as well as fine-tuning.
- **Transformer:** each lap is cut into 50 patches of 15 samples. Four layers, width 96, four heads, learned positions, and the average of the patches goes to the classifier.
- **Pretraining:** half the patches are hidden and the model predicts them (mean squared error), 200 epochs.
- **Fine-tuning:** 1,500 steps with batches of 64 for every model and label budget, so small budgets are not trained for less. The checkpoint with the lowest loss on the validation circuit is kept.
- **Comparison:** the same Transformer from the same starting weights without pretraining, and the CNN from section 4. The CNN uses a learning rate of 3e-3 and the Transformers 5e-4. Neither was tuned.
- **Seeds:** three.

### Results

| Labelled laps per driver and race | CNN | Transformer, pretrained | Transformer, from scratch | Gain from pretraining |
|---|:---:|:---:|:---:|:---:|
| 2 | 46.5% (40–52) | 16.8% (13–21) | 15.5% (12–19) | +1.2 (−2.9 to +5.2) |
| 5 | 57.0% (52–62) | 20.5% (16–25) | 18.0% (13–23) | +2.5 (−2.9 to +7.8) |
| All | 61.7% (57–66) | 23.9% (20–28) | 25.1% (20–30) | −1.2 (−5.9 to +3.3) |

Intervals are 95% bootstrap intervals over driver-race groups and seeds.

### Reading the results

- The gain from pretraining includes zero at every budget.
- All validation laps are labelled in every setting, so the small budgets are less strict than they look. This is the same for all three models.
- A likely reason for the gap is position. The Transformer learns what happens at each point of a lap, which changes from circuit to circuit, while the CNN averages over the lap and ignores where a pattern occurred. This was not tested.
- With other settings, more laps or relative positions the Transformer could do better.

---

## 11. Dashboard internals

**Blind test.** It uses only predictions from models that did not train on the lap. The CNN and the unseen-circuit XGBoost never saw the circuit. The same-circuit XGBoost may have seen other laps from that race.

**Your lap.** [`lap_upload.py`](../app/lap_upload.py) recognises common column names, accepts km/h, mph or m/s and pedals as 0–1 or 0–100, and needs at least 150 rows. If there is a time column, the lap is first placed on even time steps, since the CNN learned from laps sampled in time.

It also checks whether the lap resembles the training data. The distance from the lap to its nearest real lap is compared with the usual distance between real laps. If fewer than 5% of real laps are that far from their neighbour, the app says the match means little. It has been tested with F1 laps and broken files, not with files from a simulator.

**Audio.** RPM sets the pitch (90–340 Hz), throttle sets the volume, and each brake application adds a short burst of noise. A lap plays about eight times faster than real time.

---

## 12. Design decisions

| Decision | Alternative | Why |
|---|---|---|
| Hold out circuits | Hold out races | The same circuit in another season is close to a repeat of the test |
| Separate validation circuit | Choose the epoch on the test circuit | Choosing on test data inflates the score |
| Resample laps | Cut or pad to 750 | Cutting lost the end of 15% of laps, and padding made lap length visible to the model |
| Resample by sample, close to even in time | Evenly in distance | Keeps time spent in each phase, such as long braking or coasting. Distance is used for corners, where position matters |
| Drop RPM, keep speed and gear | Drop all three | RPM is mostly the engine. Speed and gear also carry the car, but the pedals alone scored only 60.7% |
| Small CNN | Larger model | There are about 3,600 laps, and laps from one race are alike |
| Median best epoch for the final model | Hold out laps to choose it | Uses all the data without choosing on test laps |
| OpenF1 for extra data | FastF1 with an account | Anyone can rerun it without signing up |
| Three seeds for car vs. driver | One seed | Pairs have fewer laps and vary more |
| Same CNN for every car-removal version | A larger model for some | Any difference then comes from the method |
| Bootstrap over driver-race groups | Over laps | Laps from one race are alike, so resampling laps gives intervals that are too narrow |
| Report every car-removal version | Only the best on 2025 | Choosing on the test season would inflate the score |

---

## 13. Corrections

**Circuits were shared between training and test.** The first version grouped laps by season and race. Every XGBoost fold had at least one test circuit that was also in training from the other season. The CNNs used one split with 2023 Bahrain, 2024 Silverstone and 2024 Singapore held out, and chose the best epoch on those same races.

| Model | First reported | Now |
|---|:---:|:---:|
| XGBoost | 61.2% | 44.7% |
| CNN | 94.2% | 93.9% |
| SupCon | 97.9% | 91.8% |

The CNN numbers look similar, but the old one covers three races and the new one all twelve.

**Laps were cut or padded.** Laps were described as resampled, but were cut or padded to 750 samples. They are now resampled.

**The first silhouette score included training laps.** It was reported as 0.51 for the CNN and 0.90 for SupCon. The current values use test circuits only.

**Teammate XGBoost scores used merged laps.** The feature code grouped laps by driver, race and lap number without the season, so lap 10 of 2023 and lap 10 of 2024 became one row in the teammate test. The main results were not affected, because they process one race at a time.

| Pair | Before | After |
|---|:---:|:---:|
| LEC / SAI | 73.0% | 70.2% |
| HAM / RUS | 71.2% | 67.5% |
| ALO / STR | 62.3% | 64.1% |
| NOR / PIA | 51.3% | 52.8% |
| VER / PER | 62.2% | 68.6% |

---

## 14. Limitations

- **The car and driver are not separated.** The six-driver accuracy describes a driver in a particular car.
- **Few drivers changed teams.** Two in section 8 and five in section 9. That is too few to say how a typical driver carries over.
- **One seed for the main results.** The teammate test shows that seeds can matter by several points. The 2-point difference between the two CNNs is not meaningful.
- **Six circuits.** Each fold is one circuit, so one unusual track moves the average.
- **Laps are not independent.** Laps from one race share weather, tyres and setup. The effective sample is much smaller than 3,582.
- **Race laps only.** Tyre age, fuel load, traffic and weather are not controlled for.
- **Brake is on or off.** The data has no brake pressure, so trail braking is only seen as pedal overlap.
- **Two data sources.** FastF1 and OpenF1 laps are sampled differently, so sections 6 and 8 to 10 should not be compared number for number.

---

## 15. Reproducing the results

The commands are in the [README](../README.md#quickstart). Each result comes from one script and is saved in `data/features/`:

| Script | Output |
|---|---|
| `src/features/engineer.py` | `all_races_features.csv` |
| `src/models/baseline.py` | `all_races_oof_predictions.csv`, `all_races_feature_importance.csv` |
| `src/models/cnn_encoder.py` | `all_races_cnn_folds.csv`, `all_races_cnn_history.csv`, `all_races_cnn_oof_predictions.csv`, `all_races_embeddings.csv`, `all_races_umap_coords.csv` |
| `src/models/contrastive_encoder.py` | `all_races_contrastive_folds.csv`, `all_races_contrastive_history.csv`, `all_races_contrastive_oof_predictions.csv`, `all_races_contrastive_embeddings.csv` |
| `src/features/corners.py` | `corner_scores.csv`, `corner_speed_traces.csv` |
| `src/models/car_vs_driver.py pairs` | `teammate_pairs.csv` |
| `src/models/car_vs_driver.py grid` | `grid_predictions.csv` |
| `src/models/car_removal.py`, then `car_removal_results.py` | `car_removal_summary.csv`, `car_removal_drivers.csv` |
| `src/models/pretrain.py`, then `pretrain_results.py` | `pretrain_summary.csv` |

Package versions are pinned in `requirements.txt`. The CNNs were trained on an Apple GPU, and sections 9 and 10 on a Kaggle T4. Other hardware can give slightly different numbers.

`pytest tests` runs 29 tests. They check that no circuit is shared between training, validation and test, that resampling covers the whole lap, that each feature matches its definition, that seasons are not merged, that centring, gradient reversal and the teammate loss behave as described, and that OpenF1 slicing and lap uploads handle bad input.
