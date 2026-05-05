# Football Player Market Value Prediction: Final Report
**CMPS451 Big Data | Team 22**

## 1. Executive Summary
This project aimed to predict a football player's market value for the upcoming season based on their current-season performance statistics and demographic data. Utilizing PySpark, our team processed a massive dataset encompassing over 40,000 players and millions of appearances. We built and evaluated several regression models, identifying the Gradient Boosted Trees (GBT) algorithm as the most effective for predicting future market values.

## 2. Dataset & Exploratory Data Analysis (Phase 1)
- **Source:** Kaggle's "Football Data from Transfermarkt".
- **Scope:** The dataset includes tables for `players`, `appearances`, and `player_valuations`.
- **Key Findings:** 
  - Market value distributions are highly right-skewed, requiring a logarithmic transformation (`log1p`).
  - Players generally hit their "prime" market value between ages 22 and 27.
  - Performance metrics (goals, assists, minutes played) correlate strongly with market value.

## 3. Data Engineering & Feature Processing (Phase 2)
The dataset required significant cleaning and aggregation using PySpark:
- **Cleaning:** We filtered out invalid rows, imputed missing heights using position medians, and mapped appearances to standard August-May football seasons.
- **Aggregation:** Match-level statistics were grouped into seasonal totals (e.g., total goals, total minutes, per-90 metrics) per player.
- **Feature Matrix:** We built two feature matrices:
  - **Model A:** Features derived strictly from pitch performance and demographics.
  - **Model B:** Included all features from Model A plus the player's *current* market value.

## 4. Model Building & Tuning (Phase 3)
We trained three machine learning algorithms using PySpark MLlib on data spanning from 2015 to 2021, validated on 2022, and tested on 2023-2024:
1. **Linear Regression**
2. **Random Forest Regressor**
3. **Gradient Boosted Trees (GBT)**

**Hyperparameter Tuning:** 
The best-performing model (GBT) was tuned using a `CrossValidator` over parameters like `maxDepth` and `maxIter`, which further minimized our Root Mean Squared Error (RMSE). 

## 5. Evaluation & Results (Phase 4)
- **Best Model:** Gradient Boosted Trees (Tuned), incorporating current market value (Model B).
- **Performance Metrics (Model B):** The tuned GBT model achieved an exceptionally strong **Test R² of 0.8924** and a **Test RMSE of 0.5226**, meaning it can explain ~89% of the variance in a player's future market value.
- **Performance Metrics (Model A - No Market Value):** To prove the impact of pitch performance alone, we trained "Model A" which excluded the player's current market value. The GBT Model A still achieved a solid **Test R² of 0.5945** and **Test RMSE of 1.0148**, proving that performance metrics and age alone can explain almost 60% of a player's future value.
- **Error Analysis:** The models heavily utilized `current_market_value` (69.4% importance), `age_at_season` (11.7%), and `league_index` (8.1%) as primary drivers for prediction.
- **Visualizations:** (Refer to the `docs/figures/` directory for visual breakdown of Model Comparison, Predicted vs Actuals, Error Distributions, and Feature Importances).

## 6. Conclusion
Predicting market values in football is inherently complex due to unquantifiable factors (e.g., media hype, contract situations, injuries). However, our GBT model successfully establishes a strong baseline estimation that heavily weights a player's recent market standing and their playing time. Future improvements could involve integrating team-level performance, injury history, and media sentiment analysis.
