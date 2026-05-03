# ⚽ Football Player Market Value Prediction
**CMPS451 Big Data | Team 22**

## Project Overview
This project builds a predictive model for estimating a football player's market value for the following season based on their current-season performance statistics. It uses the [Football Data from Transfermarkt](https://www.kaggle.com/datasets/davidcariboo/player-scores) dataset from Kaggle.

## Team 22 Members & Responsibilities
| Member | Phase | Scope |
|--------|-------|-------|
| **Mahmoud Attia** | Phase 1 | Dataset Download, EDA, Data Dictionary, Repo Setup |
| **Mohamed Ashraf** | Phase 2 | Data Cleaning, PySpark Setup, Feature Engineering |
| **Ahmed Sameh** | Phase 3 | Model Building & Tuning (Linear Regression, Random Forest, GBT) |
| **Mohamed Reda** | Phase 4 | Evaluation, Visualization, Final Report & Slides |

## Project Structure
```
project/
├── README.md                    # This file
├── requirements.txt             # Python dependencies
├── data/
│   └── raw/                     # Downloaded Kaggle CSVs (auto-populated by notebook)
├── notebooks/
│   └── 01_eda.ipynb             # EDA: download, analysis, visualizations
├── src/                         # (Future) PySpark pipeline code
└── docs/
    ├── Team_22.pdf              # Original project proposal
    ├── data_dictionary.md       # Column documentation for all tables
    └── implementation_plan.md   # Workload breakdown per team member
```

## Setup Instructions
```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Set up Kaggle API credentials
#    Place your kaggle.json in ~/.kaggle/kaggle.json
#    (Get it from https://www.kaggle.com/settings -> API -> Create Token)

# 3. Run the EDA notebook — it will auto-download the dataset
jupyter notebook notebooks/01_eda.ipynb
```

## Dataset
- **Source:** [Kaggle — Football Data from Transfermarkt](https://www.kaggle.com/datasets/davidcariboo/player-scores)
- **Core tables used:** `players.csv`, `appearances.csv`, `player_valuations.csv`
- **Auto-downloaded** by the notebook on first run via `kagglehub`

## Key EDA Findings
- Market value is highly right-skewed → `log1p` transform recommended
- Attackers have the highest median values; Goalkeepers lowest
- Player prime years for market value: ages 22–27
- Goals, assists, and minutes played correlate positively with value
- Post-2015 significant market value inflation across all positions
