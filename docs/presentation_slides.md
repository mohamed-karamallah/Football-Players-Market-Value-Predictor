---
marp: true
theme: default
paginate: true
header: 'CMPS451 Big Data | Team 22'
footer: 'Football Player Market Value Prediction'
---

# ⚽ Football Player Market Value Prediction
**CMPS451 Big Data - Team 22**

Mahmoud Attia | Mohamed Ashraf | Ahmed Sameh | Mohamed Reda

---

# 🎯 Project Objective

**Goal:** Predict a football player's market value for the *next* season based on their *current* season performance.

**Why it matters:**
- Clubs need data-driven valuation models for transfers.
- Agents require baseline metrics for contract negotiations.
- Football analytics is a rapidly growing field requiring Big Data solutions.

---

# 📊 The Data
**Source:** Kaggle (Football Data from Transfermarkt)

**Scale & Tools:**
- **~47,000** Players
- **~1.8 Million** Appearances
- **~616,000** Valuations
- **Tech Stack:** PySpark, Pandas, Seaborn, Jupyter

---

# 🧹 Data Processing & Feature Engineering

1. **Cleaning:** Imputed missing values (e.g., player heights based on position medians).
2. **Aggregation:** Rolled up per-match data into seasonal totals (goals, assists, minutes).
3. **Target Variable:** Shifted market valuations by one season to predict the *future* value.
4. **Log Transformation:** Applied `log1p` to correct the heavily right-skewed market values.

---

# 🤖 Modeling Approach

We trained 3 models using **PySpark MLlib**:
1. Linear Regression
2. Random Forest
3. Gradient Boosted Trees (GBT)

**Chronological Split (to avoid data leakage):**
- Train: 2015-2021
- Validation: 2022
- Test: 2023-2024

---

# 📈 Results & Evaluation

**Winner: Gradient Boosted Trees (Tuned)**
- **Model B (With Current Value):** Test R² = 0.8924 | Test RMSE = 0.5226
- **Model A (No Current Value):** Test R² = 0.5945 | Test RMSE = 1.0148
- **Takeaway:** Pitch stats alone (Model A) explain ~60% of future value, but adding the *current market value* (Model B) drastically improves predictions to ~89%.

**Key Drivers (Feature Importance):**
1. Current Market Value (69.4%)
2. Age (11.7%)
3. League Prestige (8.1%)
4. Total Minutes Played (3.0%)

---

# 🚀 Conclusion & Future Work

**Conclusion:** 
A player's recent valuation and consistent playing time are the strongest predictors of future value. 

**Future Enhancements:**
- Incorporate injury history and contract expiration dates.
- Add team-level metrics (e.g., club ranking, league prestige).
- Sentiment analysis on media and fan reactions.

---
# Thank You! ⚽
**Questions?**
