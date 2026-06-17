# ⚾ MLB Game Outcome Prediction using Machine Learning & Deep Learning

> Predicting Major League Baseball (MLB) home team win probability using game-level statistics, player clustering, and ensemble models.

---

## Overview

This project builds an end-to-end machine learning pipeline to predict MLB game outcomes (home team win/loss) from player-level statistics. It covers two full seasons (2024 & 2025) and includes:

- **Multi-source data collection** via Statcast API, Baseball-Reference web scraping, and pybaseball
- **Unsupervised player typing** using K-Means clustering (batters & pitchers separately)
- **Feature engineering** at the game level: rolling stats, player-type composition per team, batting/pitching aggregates
- **Supervised classification** with Logistic Regression, Random Forest, XGBoost, LightGBM, and MLP (TensorFlow)
- **Production-ready inference interface** for predicting upcoming game outcomes

Sports outcome prediction is an inherently noisy binary classification problem (~60% theoretical ceiling in many studies). This project explores whether structured player-type features can capture team composition effects beyond raw statistics.

---

## Pipeline Architecture

```
┌────────────────────────────────────────────────────────────────┐
│                        DATA COLLECTION                          │
│  Statcast API (pybaseball) → Game logs, player-level stats     │
│  Baseball-Reference (CloudScraper) → Boxscores, team totals    │
│  Excel / CSV files → Season batting & pitching statistics      │
└─────────────────────────────┬──────────────────────────────────┘
                              │
┌─────────────────────────────▼──────────────────────────────────┐
│                     PLAYER CLUSTERING                           │
│  Batters  : K-Means on {BA, OBP, SLG, ISO, BB%, K%, HR/PA}   │
│  Pitchers : K-Means on {ERA, WHIP, K/9, BB/9, HR/9, GS}      │
│  Visualization via PCA (2D scatter)                            │
└─────────────────────────────┬──────────────────────────────────┘
                              │
┌─────────────────────────────▼──────────────────────────────────┐
│                    FEATURE ENGINEERING                          │
│  Per-game team batting aggregates  (OPS, BA, OBP, SLG, R)     │
│  Per-game team pitching aggregates (ERA, WHIP, K/9, BB/9)     │
│  Player-type composition counts    (Batter_Type_N, ...)        │
│  Rolling averages & win streaks    (temporal features)         │
│  Difference features               (home − away deltas)        │
│  Feature selection via SelectFromModel (Random Forest)         │
└─────────────────────────────┬──────────────────────────────────┘
                              │
┌─────────────────────────────▼──────────────────────────────────┐
│                    MODEL TRAINING                               │
│  Logistic Regression │ Random Forest │ XGBoost │ LightGBM      │
│  MLP (128→64→32, BatchNorm, Dropout, Adam)                     │
│  Temporal train/test split (80% early games / 20% late games)  │
│  Threshold optimization via Precision-Recall curve             │
└─────────────────────────────┬──────────────────────────────────┘
                              │
┌─────────────────────────────▼──────────────────────────────────┐
│               PREDICTION INTERFACE                              │
│  Load trained model + scaler → Input new game features         │
│  Output win probability + optimal decision threshold           │
└────────────────────────────────────────────────────────────────┘
```

---

## Results

### 2024 Season (Test set: 285 games out of 1,423)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|-------|----------|-----------|--------|----|---------|
| Logistic Regression (tuned) | **0.625** | 0.601 | 0.667 | 0.632 | 0.660 |
| XGBoost (tuned) | 0.621 | 0.606 | 0.623 | 0.614 | **0.663** |
| Random Forest (tuned) | 0.597 | 0.573 | 0.652 | 0.610 | 0.629 |
| LightGBM (tuned) | 0.579 | 0.558 | 0.630 | 0.592 | 0.625 |
| MLP (TensorFlow) | 0.575 | 0.542 | 0.790 | 0.643 | 0.652 |

> **Best ROC-AUC: XGBoost (0.663)** — selected as the primary model for the prediction interface.  
> A coin-flip baseline is 0.500 AUC. Sports outcome prediction typically saturates around 0.60–0.65 AUC given inherent game randomness.

### 2025 Season (ongoing — model retrained with updated data)

Models retrained on 2025 season game logs with an improved feature set including:
- Full player-type composition features (K-Means re-clustered for 2025)
- Difference features (home − away team stat deltas)
- Threshold-optimized predictions via F1-maximization

---

## Project Structure

```
Baseball_project/
├── 2024/                                    # 2024 season analysis
│   ├── 1_Data set.ipynb                     # Load & clean season player stats (Excel)
│   ├── 2_pybaseball.ipynb                   # Scrape game logs via Baseball-Reference
│   ├── 3_Boxscore_URL_Generation.ipynb      # Generate valid boxscore URLs
│   ├── 4_Player_Boxscore_Processing.ipynb   # Scrape per-game player stats (BeautifulSoup)
│   ├── 5_Player_Type_Integration.ipynb      # Merge player cluster labels with game stats
│   ├── 6_Feature_Engineering.ipynb          # Game-level feature aggregation (84 features → baseline)
│   ├── 7_EDA.ipynb                          # Exploratory data analysis & correlation
│   ├── 8_Advanced_Feature_Engineering.ipynb # Rolling averages, win streaks
│   ├── 8.1_Final_EDA.ipynb                  # Final feature review before modeling
│   ├── 8.2_Feature_Selection.ipynb          # SelectFromModel feature pruning
│   ├── 9_Model_Training_Evaluation.ipynb    # Logistic Regression & Random Forest baseline
│   ├── 9.1_Advanced_Model_Training.ipynb    # XGBoost, LightGBM, hyperparameter tuning
│   ├── 10_Deep_Learning_Models.ipynb        # MLP with BatchNorm, Dropout, EarlyStopping
│   └── 11_Prediction_Interface.ipynb        # Inference pipeline for new games
│
└── 2025/                                    # 2025 season analysis (updated pipeline)
    ├── 1_data_collection_and_preprocessing_2025.ipynb   # Statcast API + scraping (rate-limit handling)
    ├── 2_Clustering_Type.ipynb                          # K-Means batter/pitcher typing + PCA viz
    ├── 2.5_Player_Game_Stats_Collection_2025.ipynb      # Per-game player stat collection
    ├── 3_Feature_Importance_Analysis_2025.ipynb         # Feature importance (RF + XGBoost)
    ├── 4_Generate_Difference_Features_2025.ipynb        # Home−Away difference features
    ├── 5_Model_Training_and_Evaluation_2025_v2.ipynb    # Full model suite with player-type features
    └── 6_Game_Predictor_2025.ipynb                      # Production predictor with threshold tuning
```

---

## Key Technical Highlights

### 1. Cloudflare-bypassing scraper
Baseball-Reference uses Cloudflare protection. Used `cloudscraper` with exponential backoff and rate limiting to collect 2,423 boxscores (2024) and 868+ games (2025) without being blocked.

### 2. Player-type composition as a team feature
Instead of just aggregating raw stats, we cluster players into archetypes (e.g., "power hitter", "contact hitter", "strikeout pitcher", "command pitcher") using K-Means. Each game's team roster composition is then encoded as a distribution over these archetypes — capturing team strategy and lineup depth signals that raw aggregates miss.

### 3. Temporal train/test split
To avoid data leakage, the dataset is split **chronologically**: early-season games form the training set, late-season games form the test set. This mirrors real prediction scenarios where a model must generalize to future games.

### 4. Threshold optimization
For the final predictor, the classification threshold is not fixed at 0.5. We sweep thresholds via the Precision-Recall curve and select the value that maximizes F1-score, allowing control over the precision/recall tradeoff depending on the use case.

---

## Tech Stack

| Category | Libraries |
|----------|-----------|
| Data Collection | `pybaseball`, `cloudscraper`, `requests`, `beautifulsoup4` |
| Data Processing | `pandas`, `numpy` |
| Visualization | `matplotlib`, `seaborn` |
| ML Models | `scikit-learn` (LogReg, RF, SelectFromModel) |
| Boosting Models | `xgboost`, `lightgbm` |
| Deep Learning | `tensorflow` / `keras` |
| Serialization | `joblib` |

---

## Setup

**Python 3.9+ recommended**

```bash
# Clone the repository
git clone https://github.com/<your-username>/Baseball_project.git
cd Baseball_project

# Install dependencies
pip install -r requirements.txt
```

### Notebook execution order

**2024 season:**
```
1 → 2 → 3 → 4 → 5 → 6 → 7 → 8 → 8.1 → 8.2 → 9 → 9.1 → 10 → 11
```

**2025 season:**
```
1 → 2 → 2.5 → 3 → 4 → 5 → 6
```

> **Note:** Notebooks 1–5 generate intermediate `.parquet` / `.csv` files used by downstream notebooks. Run them in order and ensure data files are present before proceeding.

---

## Data Sources

| Source | Method | Data |
|--------|--------|------|
| [Baseball-Reference](https://www.baseball-reference.com) | CloudScraper + BeautifulSoup | Boxscores, team scores, player batting/pitching per game |
| [Statcast](https://baseballsavant.mlb.com) via `pybaseball` | API | Game logs, game IDs, home/away teams |
| `pybaseball` season stats | API | Cumulative season batting & pitching stats |

---

## Limitations & Future Work

- **Data coverage**: Player-type matching rate was ~90% for batters and ~67% for pitchers due to name normalization across sources. Improving entity resolution would add signal.
- **Pitcher lineup**: Starting pitcher identity is a strong predictive signal not fully captured by cluster counts alone. Incorporating SP name or SP-level rolling ERA could help.
- **Betting line integration**: Incorporating Vegas odds as a meta-feature would likely push AUC above 0.65, as market prices aggregate a large amount of information.
- **Real-time inference**: The current predictor requires pre-game player stats. Extending to use projected lineups would enable true pre-game predictions.

---

## Author

Developed as a **Capstone Design project** exploring whether player composition modeling improves game outcome prediction in MLB.
