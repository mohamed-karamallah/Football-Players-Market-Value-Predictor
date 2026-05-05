# Football Player Market Value Prediction: Final Report
**CMPS451 Big Data | Team 22**

## I. Brief Problem Description
The objective of this project is to predict a football player's market value for the upcoming season based on their current-season pitch performance (goals, assists, minutes played) and demographic data (age, height, league, position). Accurately forecasting market value is critical for clubs managing transfer budgets and agents negotiating contracts, but it requires processing millions of historical records, making it a perfect use case for Big Data tools like PySpark.

## II. Project Pipeline
Our project was executed in four distinct phases:
1. **Phase 1 (Data Ingestion & EDA):** Downloading Kaggle data (`players.csv`, `appearances.csv`, `player_valuations.csv`) and performing initial data exploration.
2. **Phase 2 (Data Cleaning & Feature Engineering):** Utilizing PySpark to clean missing values, aggregate match-level data into seasonal totals, and construct the final feature matrices.
3. **Phase 3 (Model Building & Tuning):** Training multiple machine learning algorithms (Linear Regression, Random Forest, Gradient Boosted Trees) and tuning hyperparameters using Cross-Validation.
4. **Phase 4 (Evaluation & Visualization):** Calculating final metrics, extracting feature importances, and generating visual charts using Pandas, Matplotlib, and Seaborn.

## III. Analysis and Solution of the Problem

### 1) Data Preprocessing
The dataset required significant transformation to be suitable for machine learning:
- **Cleaning:** Invalid rows were filtered out, and missing player heights were imputed using the median height of their respective field positions.
- **Aggregation:** We mapped individual appearances to standard August-May European football seasons. Match-level statistics were grouped and summed to create seasonal totals per player.
- **Feature Matrix:** We built a comprehensive Spark DataFrame joining player demographics with their aggregated seasonal performance metrics.

### 2) Visualization
During exploratory data analysis, we discovered that market value distributions are highly right-skewed (most players are worth less than €5M, while a tiny fraction are worth over €100M). To normalize this for regression modeling, we applied a logarithmic transformation (`log1p`) to the target variable.

### 3) Extracting Insights from Data
Initial analysis revealed two major insights:
- **Peak Prime:** Players generally hit their maximum market value between the ages of 22 and 27.
- **Playing Time:** Total minutes played serves as a much stronger universal indicator of a player's quality than goals or assists, as it applies equally to defenders and goalkeepers.

### 4) Model/Classifier Training
To prevent data leakage, we applied a strict chronological split:
- **Train:** 2015 to 2021 seasons
- **Validation:** 2022 season
- **Test:** 2023 and 2024 seasons

We trained three algorithms using PySpark MLlib: Linear Regression, Random Forest Regressor, and Gradient Boosted Trees (GBT). We tested two variations of the data: **Model A** (pitch performance only) and **Model B** (pitch performance + current market value).

## IV. Results and Evaluation

### 1) Model Accuracy on Train, Test, and Validation Data
The Gradient Boosted Trees algorithm (Model B) vastly outperformed the other models. After hyperparameter tuning (`maxDepth=5`, `maxIter=80`), the final GBT model achieved the following metrics:
- **Validation R²:** 0.8827 | **Validation RMSE:** 0.5515
- **Test R²:** 0.8924 | **Test RMSE:** 0.5226
*Note: The model successfully explains roughly 89% of the variance in future market values, proving that "current market value" combined with pitch performance is a highly reliable predictor.*

### Case Studies: Specific Player Predictions
To evaluate how the model translates to real-world players in the 2023/2024 test set, we queried three distinct profiles:

- **Kevin De Bruyne (The Aging Veteran) - 2023**
  - Current Value: €50.0M | **Predicted Value:** €19.1M | Actual Value: €20.0M
  - *Analysis:* Highly accurate. The model correctly identified that his advanced age and declining total minutes would cause his market value to drop significantly.

- **Alisson Becker (Highly Accurate Profile) - 2023**
  - Current Value: €28.0M | **Predicted Value:** €18.7M | Actual Value: €20.0M
  - *Analysis:* Phenomenally accurate prediction (only €1.3M off). Goalkeepers typically experience a steady decline post-30, and the model mapped Alisson's trajectory with near-perfect precision.

- **Erling Haaland (The Outlier) - 2023**
  - Current Value: €180.0M | **Predicted Value:** €107.3M | Actual Value: €180.0M
  - *Analysis:* **Outlier.** For players at the absolute ceiling of the market (€150M+), the model suffers from "regression toward the mean." Because 99% of players are worth less than €50M, tree-based models struggle to comprehend super-extreme valuations and conservatively pull the prediction downward, heavily undervaluing absolute superstars.

## V. Unsuccessful Trials that were not included in the final solution
1. **Model A (No Current Market Value):** We attempted to predict future value using only goals, assists, and age (ignoring their current price tag). This trial only achieved a Test R² of 0.5945. While decent, it proved that excluding the player's current financial standing results in vastly inferior predictions.
2. **Linear Regression:** Standard Linear Regression failed to capture the non-linear relationship of age (values rise until 27, then fall), resulting in the worst performance across the board (Test R² of 0.34 for Model A).
3. **Extreme Hyperparameter Grid:** We initially attempted to tune the GBT model using a massive grid (`maxDepth=7`, `maxIter=120` across 3 folds). This caused the JVM (Java Virtual Machine) to run out of physical RAM and crash completely. We had to reduce the grid to successfully complete training.

## VI. Any Enhancements and future work
1. **Injury History Tracking:** Incorporating data on days spent injured would heavily improve predictions for players whose value dropped unexpectedly.
2. **Contract Expiration Dates:** A player's transfer value plummets when they have less than 12 months on their contract; adding this feature would drastically improve real-world accuracy.
3. **Team/League Prestige Metrics:** Adding the club's UEFA coefficient ranking would help the model understand the inherent "premium" placed on players at clubs like Real Madrid or Manchester City.
4. **Sentiment Analysis:** Scraping Twitter/Reddit data to gauge public hype could help predict valuations for young "wonderkids" before their pitch stats reflect their fame.
