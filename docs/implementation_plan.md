# CMPS451 Big Data Project — Team 22 Restructured Workload

## Strategy: Mahmoud Delivers First, Team Continues

**Goal:** Mahmoud Attia completes and delivers a **small, self-contained, zero-dependency chunk** of the project right now, then hands off the heavy lifting to the team. He takes the **lightest piece (~20%)** that logically comes first.

---

## Project Phases Recap

| Phase | Weight |
|-------|--------|
| Data Understanding, Cleaning & EDA | 20% |
| Feature Engineering | 20% |
| PySpark Pipeline Integration | 20% |
| Model Building & Tuning | 25% |
| Evaluation, Visualization & Report | 15% |

---

## 👤 Mahmoud Attia (You) — *Delivers NOW*

### Your Scope: Dataset Download + EDA Only (~20%)

You take the **absolute minimum first step** — explore and understand the data. No modeling, no Spark complexity, no feature engineering. Just get the data, look at it, and document what's there.

| # | Task | Details |
|---|------|---------|
| 1 | **Download the dataset** | All relevant tables from the [Kaggle dataset](https://www.kaggle.com/datasets/davidcariboo/player-scores) (`players`, `appearances`, `player_valuations`) |
| 2 | **Exploratory Data Analysis (EDA)** | Shape, dtypes, null counts, value distributions, key column stats, visualizations (histograms, correlation heatmap) |
| 3 | **Data dictionary doc** | Document all columns, data types, missing value rates, and notes so the team understands the dataset |
| 4 | **GitHub repo setup** | Create the repo, folder structure, README, requirements.txt |

### Your Deliverables (What You Submit)

```
project/
├── README.md                    # Project overview, setup instructions
├── requirements.txt             # Dependencies
├── data/raw/                    # Original Kaggle CSVs
├── notebooks/
│   └── 01_eda.ipynb             # EDA notebook with visualizations
└── docs/
    ├── Team_22.pdf
    └── data_dictionary.md       # Column docs, missing value summary
```

### Why This Works for You
- ✅ **Zero dependencies** — starts and finishes with no one else's input
- ✅ **Lightest piece** — ~20%, the smallest fair share
- ✅ **Still meaningful** — EDA is a required, graded deliverable and the team needs it
- ✅ **Done quickly** — realistically completable in a few hours

---

## Remaining Team — Picks Up After Mahmoud

### 👤 Mohamed Ashraf — *Data Cleaning + Spark Setup + Feature Engineering* (~30%)

The heaviest phase. Takes Mahmoud's raw EDA and builds the actual pipeline.

| Task | Details |
|------|---------|
| Multi-table joins | Join `players` + `appearances` + `player_valuations` across seasons |
| Data cleaning | Handle nulls, remove outliers (IQR/z-score), validate season consistency |
| PySpark environment setup | SparkSession config, convert DataFrames to Spark, SparkSQL EDA queries |
| Seasonal aggregations | Goals, assists, minutes, cards per player per season |
| Target variable construction | Map season N stats → season N+1 market value |
| Encode categoricals | Position (one-hot), nationality, league level |

**Deliverable:** Clean Spark-native feature matrix ready for `VectorAssembler`.

---

### 👤 Ahmed Sameh — *Model Building & Tuning* (~27%)

Starts from Ashraf's finalized feature matrix.

| Task | Details |
|------|---------|
| Train/Val/Test split | Season-aware split to avoid data leakage |
| Linear Regression | PySpark MLlib `LinearRegression` |
| Random Forest Regressor | PySpark MLlib `RandomForestRegressor` |
| Gradient Boosting | PySpark MLlib `GBTRegressor` |
| Hyperparameter tuning | `CrossValidator` with param grids |
| MLlib pipeline | `VectorAssembler` → `StandardScaler` → Model |

**Deliverable:** 3 trained, tuned models saved + comparison table.

---

### 👤 Mohamed Reda — *Evaluation, Visualization & Report* (~23%)

Starts from trained models.

| Task | Details |
|------|---------|
| RMSE & R² computation | On train, validation, test for all 3 models |
| Predicted vs. Actual plots | Scatter plots per model |
| Feature importance charts | From Random Forest & GBT |
| Residual & error analysis | Distribution of errors, bias check |
| Final report writing | Compile methodology, results, conclusions |
| Presentation slides | Class demo preparation |

**Deliverable:** Complete evaluation report + visualizations + final report + slides.

---

## Weight Summary

| Member | Scope | Weight | When |
|--------|-------|--------|------|
| **Mahmoud Attia** | Dataset Download + EDA + Repo Setup | **~20%** | **NOW ✅** |
| Mohamed Ashraf | Data Cleaning + Spark Setup + Feature Engineering | **~30%** | After Mahmoud |
| Ahmed Sameh | Model Building + Tuning (3 models in MLlib) | **~27%** | After Ashraf |
| Mohamed Reda | Evaluation + Visualization + Report + Slides | **~23%** | After Sameh |

> [!TIP]
> Ashraf gets the heaviest chunk (~30%) since it covers both the Spark pipeline AND feature engineering — the two most technically complex parts after the EDA is done.

---

## Handoff Diagram

```mermaid
graph LR
    A["<b>Mahmoud Attia</b><br/>EDA + Repo Setup<br/>~20% — NOW ✅"] --> B["<b>Mohamed Ashraf</b><br/>Cleaning + Spark + Features<br/>~30%"]
    B --> C["<b>Ahmed Sameh</b><br/>Model Building + Tuning<br/>~27%"]
    C --> D["<b>Mohamed Reda</b><br/>Evaluation + Report<br/>~23%"]
    
    style A fill:#7ed321,color:#fff
    style B fill:#d0021b,color:#fff
    style C fill:#f5a623,color:#fff
    style D fill:#4a90d9,color:#fff
```

---

## What Mahmoud Hands Off

> [!IMPORTANT]
> When you finish, Ashraf receives:
> 1. **GitHub repo** with structure and README
> 2. **Raw dataset** downloaded and organized in `data/raw/`
> 3. **EDA notebook** (`01_eda.ipynb`) — null analysis, distributions, correlations
> 4. **Data dictionary** (`data_dictionary.md`) — every column documented

Ashraf clones the repo and immediately starts cleaning + Spark. No overlap, no confusion.

---

## Open Questions

> [!IMPORTANT]
> **Q1:** Should I start building this now? I can set up the project, download the dataset, and begin the EDA + cleaning + PySpark pipeline immediately.

> [!NOTE]
> **Q2:** Do you want the notebooks to run on local PySpark, Google Colab, or Databricks? This affects the Spark setup code.
