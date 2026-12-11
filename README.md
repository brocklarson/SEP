# Triplet Loss for Solar Energetic Particle (SEP) Prediction

Metric learning for extreme class imbalance in multivariate space-weather time series.

## Abstract

Solar energetic particle (SEP) events release high-energy protons that can damage spacecraft, endanger astronauts, and disrupt communications, making early prediction important in space weather research. SEP prediction from multivariate time series is hampered by extreme class imbalance, with SEP windows making up less than one percent of a dataset spanning 1998 to 2013. Imbalance of this kind is usually addressed by resampling, augmenting, or cleaning the data, while metric learning has received limited attention for SEP prediction.

In this work, we investigate triplet loss, which draws SEP windows together in an embedding space and separates them from non-SEP windows, to address imbalance without modifying the data. An encoder is trained with class-balanced SEP sampling, drawing most non-SEP windows from those closest to SEP windows in the embedding, and triplets are mined from both semi-hard and hard negatives. A classifier is then fit on the frozen embeddings.

Triplet training improves prediction over untrained encoders across most combinations of encoder and classifier, and embedding analysis shows that it yields more compact SEP windows. These gains arise without synthetic samples or removal of training data, showing that metric learning can address class imbalance without modifying the dataset.

![Method Overview](./assets/method_overview.png)

## Table of Contents

- [Setup](#setup)  
- [Repository Structure](#repository-structure)  
- [Pipeline Overview](#pipeline-overview)  
- [Triplet Loss Configuration](#triplet-loss-configuration)  
- [Hyperparameter Search](#hyperparameter-search)  
- [Results](#results)  

---

## Setup

Install all dependencies listed in `requirements.txt`:

```bash
pip install -r requirements.txt
```

## Repository Structure

The `dataset/` folder contains 10 input channels: raw per-channel OMNI/GOES time series stored as gzipped CSVs. These are the inputs to the preprocessing step.

Run the notebooks in `src/` **in order**, since each depends on the output of the previous one.

| Step | Notebook | Description |
|:----:|----------|-------------|
| 1 | `1_preprocessing.ipynb` | Builds the multivariate time series dataset from the raw per-channel CSVs in `dataset/` and produces the chronological 70/10/20 train/validation/test split used by every downstream experiment. |
| 2 | `2_baseline.ipynb` | Runs a range of classifiers on the dataset and reports test-set metrics to compare against the final model. |
| 3 | `3_triplet_loss.ipynb` | Applies triplet loss with multiple encoders (CNN, RNN, GRU, LSTM), then combines various classifiers with each encoder while running a Sobol-based hyperparameter search. |
| 4 | `4_evaluation.ipynb` | Computes evaluation metrics, embedding analysis, and ablation tests using the best reference configuration from triplet loss. |

---

## Pipeline Overview

### 1. Build the dataset

- Read the last 288 columns from each of the 10 per-feature CSVs and check for `NaN` / `inf` values.
- Convert labels to a binary SEP / NSEP classification.
- Stack into an `X` tensor of shape `(N, 288, 10)` and a `y` tensor of shape `(N,)`.

### 2. Split chronologically

Split the data 70/10/20 (train/validation/test) in time order, preserving the class imbalance in every split.

### 3. Normalize per feature

A hybrid scheme is used, with the transform chosen according to each channel's statistical behavior.

| Channel | Normalization |
|:-------:|---------------|
| $F$ | Log + Z-score |
| $N_p$ | Log + Z-score |
| $P_4$ | Log + Z-score |
| $P_5$ | Log + Z-score |
| $P_6$ | Log + Z-score |
| $T_p$ | Log + Z-score |
| $V$ | Z-score |
| $V_x$ | Z-score |
| $X_l$ | Log + Z-score |
| $X_s$ | Log + Z-score |

### 4. Baseline classifiers

Classifiers are tuned on the validation set and evaluated on the test set (see [Baseline Results](#baseline-classification-results)).

### 5. Triplet loss

See [Triplet Loss Configuration](#triplet-loss-configuration) and [Hyperparameter Search](#hyperparameter-search).

### 6. Evaluation

See [Results](#results) for baselines, ablation study, and embedding analysis.

---

## Triplet Loss Configuration

| Component | Setting |
|-----------|---------|
| Distance | Euclidean |
| Encoders | 1-D CNN, RNN, GRU, LSTM, and an MLP on catch22 features |
| Triplet mining | Hard and semi-hard NSEP negatives |
| Hard-negative refresh | Pool rebuilt every 250 steps as the embedding space changes |
| Downstream classifiers | Logistic Regression, Centroid, kNN, SVM, XGBoost |
| Training length | 1,000 gradient steps at batch size 256 (≈ 20.6 epochs)* |

**Experiments**

- Run each classifier on untrained (random) encoders to confirm that triplet loss adds value.
- Tune hyperparameters with a Sobol-based search (below).

## Hyperparameter Search

Parameters are sampled with `rng` over a Sobol-based search.

### Encoder and triplet loss (shared)

| Parameter | Search space |
|-----------|--------------|
| Learning rate | `10 ** rng.uniform(-5, -3)` |
| Weight decay | `10 ** rng.uniform(-2.5, -1.0)` |
| Margin | `rng.uniform(0.2, 0.6)` |
| Dropout | `rng.choice([0.2, 0.3, 0.4, 0.5])` |
| Hidden channels | `rng.choice([32, 64, 128])` |
| Embedding dimensions | `rng.choice([16, 32])` |
| Hard anchor fraction | `rng.uniform(0.0, 0.8)` |
| Hard negatives pool size | `10 ** rng.uniform(2.0, 3.5)` |
| Include hard negatives | `rng.choice([True, False])` |

### Classifier-specific

| Classifier | Parameter | Search space |
|------------|-----------|--------------|
| kNN | k | `rng.choice([5, 10, 20, 40, 80])` |
| SVM | Kernel | `rng.choice(["linear", "rbf"])` |
| SVM | C | `10 ** rng.uniform(-2, 1)` |
| SVM | Gamma | `10 ** rng.uniform(-3, -1)` |
| XGBoost | Max depth | `rng.choice([2, 3, 4, 6])` |
| XGBoost | Min child weight | `rng.choice([1, 5, 10, 20])` |
| XGBoost | N estimators | `rng.choice([100, 200, 400])` |
| XGBoost | Learning rate | `10 ** rng.uniform(-2, -0.7)` |
| XGBoost | Colsample by tree | `rng.choice([0.3, 0.5, 0.8, 1.0])` |

---

## Results

All results are reported as True Skill Statistic (TSS), mean ± standard deviation on the test set.

### Baseline Classification Results

| Model  | TSS |
|-------|:---:|
| XGBoost |  **0.655 ± 0.008** |
| LSTM | 0.627 ± 0.015 |
| RNN | 0.613 ± 0.032 |
| GRU | 0.595 ± 0.032 |
| MLP | 0.520 ± 0.013 |
| SVM (w/ catch22 features) | 0.488 ± 0.000 |
| Logistic Regression | 0.430 ± 0.000 |
| CNN | 0.423 ± 0.075 |

### Alternative Loss Functions

| Loss | TSS |
|------|:---:|
| Focal | 0.655 ± 0.008 |
| Cross Entropy | 0.645 ± 0.039 |
| Hinge | 0.628 ± 0.036 |

### Triplet Loss Results
 
Each classifier is fit on frozen embeddings from the encoder named in the column header. Table (a) uses triplet-trained encoders; table (b) uses the same encoders untrained, which isolates the contribution of triplet training. The best score overall is in bold.
 
#### (a) Triplet-trained encoders
 
| Classifier | CNN | GRU | LSTM | MLP |
|------------|:---:|:---:|:----:|:---:|
| LogReg | 0.554 ± 0.065 | **0.667 ± 0.021** | 0.603 ± 0.028 | 0.502 ± 0.095 |
| Centroid | 0.528 ± 0.035 | 0.557 ± 0.013 | 0.607 ± 0.030 | 0.498 ± 0.038 |
| kNN | 0.398 ± 0.051 | 0.516 ± 0.010 | 0.566 ± 0.022 | 0.438 ± 0.100 |
| SVM | 0.556 ± 0.063 | 0.555 ± 0.016 | 0.603 ± 0.028 | 0.508 ± 0.091 |
| XGBoost | 0.611 ± 0.052 | 0.545 ± 0.027 | 0.576 ± 0.036 | 0.461 ± 0.112 |
 
#### (b) Untrained encoders
 
| Classifier | CNN | GRU | LSTM | MLP |
|------------|:---:|:---:|:----:|:---:|
| LogReg | 0.483 ± 0.060 | 0.559 ± 0.034 | 0.502 ± 0.152 | 0.331 ± 0.111 |
| Centroid | 0.431 ± 0.074 | 0.474 ± 0.045 | 0.425 ± 0.194 | 0.346 ± 0.063 |
| kNN | 0.070 ± 0.134 | 0.012 ± 0.044 | −0.011 ± 0.020 | 0.001 ± 0.070 |
| SVM | 0.424 ± 0.071 | 0.597 ± 0.024 | 0.573 ± 0.022 | 0.326 ± 0.120 |
| XGBoost | 0.446 ± 0.106 | 0.638 ± 0.030 | 0.552 ± 0.053 | 0.170 ± 0.074 |