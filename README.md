# ⚾ MLB Game Outcome Prediction — Batter & Pitcher Archetype Portfolio

> **Capstone Design Project** | Chonnam National University, Dept. of Industrial Engineering  
> *Predicting MLB home team win/loss using player-type composition and advanced feature engineering*

---

## The Core Finding

> **Feature engineering quality beats algorithm complexity.**

This project started with a straightforward prediction task — but the most important result wasn't the final accuracy number. It was discovering *why* the first model failed, diagnosing the root cause, and fixing it through principled feature design.

---

## Research Story: Failure → Diagnosis → Fix → Success

### Stage 1 — Initial Model: Systematic Bias Discovered

The first version used Home/Away flags as direct features alongside rolling stats and player-type distributions. The results were alarming:

| Model | Accuracy | ROC-AUC | Problem |
|-------|----------|---------|---------|
| MLP | 51.8% | 0.521 | **Always predicted Away team win** |
| LightGBM | 53.3% | 0.537 | **Always predicted Home team win** |
| Logistic Regression | 54.5% | 0.553 | — |
| XGBoost | 52.5% | 0.530 | — |
| Random Forest | 54.0% | 0.548 | — |

The models weren't comparing team strengths — they were pattern-matching on the Home/Away label. A single categorical variable was dominating all decisions.

### Stage 2 — Root Cause: The Home/Away Trap

The model's question was: *"Is Team A good? And is it the Home team?"*

It should have been: *"How much stronger is Team A compared to Team B right now?"*

### Stage 3 — Fix: Difference + Interaction Features

Removed all Home/Away identity features. Replaced them with:

- **Difference features** — `home_stat − away_stat` for every rolling metric (BA, ERA, OPS, SO, BB, …)
- **Interaction features** — `home_BatterType_N_count × away_PitcherType_M_count` (matchup archetypes)

### Stage 4 — Result: +12% Accuracy, Bias Eliminated

| Model | Before | After | Change |
|-------|--------|-------|--------|
| **MLP** | 51.8% | **63.8%** | **+12.0%** ✅ Target exceeded |
| Logistic Regression | 54.5% | 60.5% | +6.0% |
| LightGBM | 53.3% | 57.6% | +4.3% |
| XGBoost | 52.5% | 55.9% | +3.4% |
| Random Forest | 54.0% | 56.5% | +2.5% |

**Target was 62%. MLP achieved 63.8%.** Every model improved. The algorithm didn't change — the features did.

---

## Why MLP Won

Interaction features encode non-linear matchup effects (e.g., power-hitter archetype vs. command-pitcher archetype). Linear models (Logistic Regression) can't fully exploit these relationships. MLP's hidden layers with ReLU activations captured the complex synergy patterns that tree-based and linear models missed.

---

## Player Archetype Clustering (K-Means + PCA)

The core idea: **team composition matters more than aggregate stats.** A lineup of three power hitters and a lineup of three contact hitters have the same raw OPS average but completely different run-scoring profiles.

### Batter Clustering — 3 Archetypes

<img src="images/batter_pca_clusters.png" width="700"/>

| Axis | Meaning |
|------|---------|
| X (PC1, 43.49% variance) | Contact/OBP ← → Power/SLG |
| Y (PC2, 18.10% variance) | Plate discipline/Speed ← → Aggressive swing |

- **Type 0** (blue): High OBP, BB% — *Table setters / Patient hitters*
- **Type 1** (green): High SO%, aggressive — *Free-swingers / Contact hitters*
- **Type 2** (purple): High SLG, ISO, HR/PA — *Power hitters / Sluggers*

### Pitcher Clustering — 3 Archetypes

<img src="images/pitcher_pca_clusters.png" width="700"/>

| Axis | Meaning |
|------|---------|
| X (PC1, 33.77% variance) | Control/Stability ← → Strikeout/Power |
| Y (PC2, 26.64% variance) | Bullpen specialist ← → Starting pitcher |

- **Type 0** (blue): High GS, IP — *Starting pitchers / Inning eaters*
- **Type 1** (green): High K/9 — *Power arms / Strikeout pitchers*
- **Type 2** (purple): Low ERA, WHIP, BB/9 — *Control specialists / Finesse pitchers*

---

## Feature Importance Analysis

What the final MLP model actually relied on:

<img src="images/feature_importance_2025.png" width="750"/>

The top features are all **difference features** — `diff_BB_bat_roll5_mean`, `diff_team_ERA_pit_roll20_mean`, `diff_win_streak_roll`, etc. The model completely abandoned Home/Away identity and instead learned pure competitive gap signals.

---

## 2024 Season — Multi-Model Benchmarks

<img src="images/model_comparison_2024.png" width="800"/>

<img src="images/roc_curves_2024.png" width="700"/>

### MLP Training History (2024)

<img src="images/mlp_training_history.png" width="750"/>

---

## 2025 Season — Model Comparison (Advanced Feature Set)

<img src="images/model_comparison_2025.png" width="800"/>

### Threshold Optimization (Precision-Recall Tradeoff)

<img src="images/threshold_optimization.png" width="700"/>

The classification threshold is optimized via F1-maximization on the Precision-Recall curve, allowing control over the precision/recall tradeoff for different use cases.

---

## Full Pipeline Architecture

```
┌─────────────────────────────────────────────────────────────┐
│  DATA COLLECTION                                             │
│  Statcast API (pybaseball) → game logs, player stats        │
│  Baseball-Reference (CloudScraper) → boxscores, scores      │
└──────────────────────────┬──────────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────────┐
│  PLAYER ARCHETYPING (K-Means Clustering)                     │
│  Batters  : OBP, SLG, ISO, BB%, SO%, HR/PA, SB, PA         │
│  Pitchers : ERA, WHIP, K/9, BB/9, HR/9, IP, GS, G, K-BB%  │
│  → 3 archetypes each, visualized via PCA                    │
└──────────────────────────┬──────────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────────┐
│  FEATURE ENGINEERING                                         │
│  Rolling averages (5/10/20 game windows)                    │
│  Win streak features                                        │
│  Difference features  : home_stat − away_stat               │
│  Interaction features : BatterType_N × PitcherType_M        │
│  Feature selection via SelectFromModel (RF, median thresh)  │
└──────────────────────────┬──────────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────────┐
│  MODEL TRAINING                                              │
│  Logistic Regression │ Random Forest │ XGBoost │ LightGBM   │
│  MLP (128→64→32, BatchNorm, Dropout, ReLU, Adam)           │
│  Temporal split: early-season train / late-season test      │
└──────────────────────────┬──────────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────────┐
│  PREDICTION INTERFACE                                        │
│  Load model + scaler → input game features                  │
│  Threshold-optimized win probability output                 │
└─────────────────────────────────────────────────────────────┘
```

---

## Project Structure

```
Baseball_project/
├── images/                                  # Visualizations
│   ├── batter_pca_clusters.png
│   ├── pitcher_pca_clusters.png
│   ├── feature_importance_2025.png
│   ├── model_comparison_2024/2025.png
│   └── ...
│
├── 2024/                                    # 2024 season (14 notebooks)
│   ├── 1_Data set.ipynb                     # Player stats load & clean
│   ├── 2_pybaseball.ipynb                   # Game log scraping
│   ├── 3_Boxscore_URL_Generation.ipynb      # URL builder
│   ├── 4_Player_Boxscore_Processing.ipynb   # Per-game player stats
│   ├── 5_Player_Type_Integration.ipynb      # Merge cluster labels
│   ├── 6_Feature_Engineering.ipynb          # Game-level aggregation
│   ├── 7_EDA.ipynb                          # Exploratory analysis
│   ├── 8_Advanced_Feature_Engineering.ipynb # Rolling stats, streaks
│   ├── 8.1_Final_EDA.ipynb
│   ├── 8.2_Feature_Selection.ipynb
│   ├── 9_Model_Training_Evaluation.ipynb    # LR & RF baseline
│   ├── 9.1_Advanced_Model_Training.ipynb    # XGBoost, LightGBM, tuning
│   ├── 10_Deep_Learning_Models.ipynb        # MLP (TensorFlow)
│   └── 11_Prediction_Interface.ipynb        # Inference pipeline
│
└── 2025/                                    # 2025 season (6 notebooks)
    ├── 1_data_collection_and_preprocessing_2025.ipynb
    ├── 2_Clustering_Type.ipynb              # K-Means + PCA
    ├── 2.5_Player_Game_Stats_Collection_2025.ipynb
    ├── 3_Feature_Importance_Analysis_2025.ipynb
    ├── 4_Generate_Difference_Features_2025.ipynb
    ├── 5_Model_Training_and_Evaluation_2025_v2.ipynb  # ← KEY: bias fix
    └── 6_Game_Predictor_2025.ipynb          # Threshold-optimized predictor
```

---

## Tech Stack

| Category | Libraries |
|----------|-----------|
| Data Collection | `pybaseball`, `cloudscraper`, `beautifulsoup4`, `requests` |
| Data Processing | `pandas`, `numpy` |
| Clustering & Dim. Reduction | `scikit-learn` (KMeans, PCA) |
| ML Models | `scikit-learn` (LogReg, RF, SelectFromModel) |
| Boosting | `xgboost`, `lightgbm` |
| Deep Learning | `tensorflow` / `keras` |
| Visualization | `matplotlib`, `seaborn` |
| Serialization | `joblib` |

---

## Setup

```bash
git clone https://github.com/Eclipse-Universe/Baseball_W-L_prediction.git
cd Baseball_W-L_prediction
pip install -r requirements.txt
```

**Run notebooks in order:**
```
2024:  1 → 2 → 3 → 4 → 5 → 6 → 7 → 8 → 8.1 → 8.2 → 9 → 9.1 → 10 → 11
2025:  1 → 2 → 2.5 → 3 → 4 → 5 → 6
```

---

## Key Limitations & Future Work

- **Park Factor, injuries, fatigue** not included as features — real-game volatility remains
- **K-Means sensitivity** to initial centroid placement; DBSCAN or GMM could offer more stable clustering
- **Time-series modeling** (LSTM/1D-CNN) could capture momentum and streak dynamics beyond rolling averages
- **XAI (SHAP/LIME)** on the final MLP would make individual game predictions interpretable for coaching staff

---

## References

- Cui, A.Y. (2020). *Forecasting Outcomes of MLB Games Using Machine Learning*. UPenn.
- Huang, M.L. & Li, Y.Z. (2021). *Use of ML and DL to Predict MLB Match Outcomes*. Applied Sciences, 11(10).
- 이기봉, 황수웅 (2023). MLB 타자의 경기력 유형에 따른 팀 승률 변화 분석. 한국체육측정평가학회지, 25(4).
- 이기봉, 황수웅 (2024). 서포트 벡터 회귀를 이용한 프로야구 팀의 승률 예측. 한국체육측정평가학회지, 26(2).

---

*Capstone Design Project — Dept. of Industrial Engineering, Chonnam National University*
