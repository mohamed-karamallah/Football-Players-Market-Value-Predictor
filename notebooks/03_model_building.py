# %% [markdown]
# # Model Building & Tuning
# **CMPS451 Big Data | Team 22 | Phase 3**
#
# Train 3 regression models using PySpark MLlib:
# 1. Linear Regression
# 2. Random Forest
# 3. Gradient Boosted Trees
#
# Each model is trained in two variants:
# - **Model A**: pitch stats only (no current market value)
# - **Model B**: includes current market value as a feature

# %% [markdown]
# ## 1. PySpark Setup & Load Data

# %%
import os, warnings
warnings.filterwarnings("ignore")

from pyspark.sql import SparkSession

# use a local scratch dir so Windows doesn't clean it mid-run
scratch_dir = os.path.join(os.path.abspath("."), "spark_temp")
os.makedirs(scratch_dir, exist_ok=True)

spark = (
    SparkSession.builder
    .appName("FootballMarketValue_Phase3")
    .master("local[*]")
    .config("spark.driver.memory", "4g")
    .config("spark.sql.shuffle.partitions", "8")
    .config("spark.ui.showConsoleProgress", "false")
    .config("spark.local.dir", scratch_dir)
    .getOrCreate()
)

print(f"Spark {spark.version} on {spark.sparkContext.defaultParallelism} cores")

# %%
import pandas as pd
from pyspark.sql import functions as F
from pyspark.ml.functions import array_to_vector

# load the feature matrix from phase 2
project_root = os.path.abspath(os.path.join(os.getcwd(), ".."))
if os.path.basename(os.getcwd()) != "notebooks":
    project_root = os.getcwd()

parquet_path = os.path.join(project_root, "data", "processed", "feature_matrix.parquet")
df = spark.read.parquet(parquet_path)

# convert feature arrays back to ML vectors
df = (
    df.withColumn("features_a", array_to_vector("features_a"))
      .withColumn("features_b", array_to_vector("features_b"))
)

print(f"Loaded: {df.count():,} rows")
df.printSchema()
df.show(5, truncate=True)

# %% [markdown]
# ## 2. Season-Aware Train / Validation / Test Split
#
# We split chronologically to avoid data leakage:
# - **Train**: 2015-2021 (7 seasons)
# - **Validation**: 2022 (for tuning)
# - **Test**: 2023-2024 (final evaluation)

# %%
train_df = df.filter(F.col("season") <= 2021)
val_df = df.filter(F.col("season") == 2022)
test_df = df.filter(F.col("season") >= 2023)

print(f"Train: {train_df.count():,} rows (seasons 2015-2021)")
print(f"Val:   {val_df.count():,} rows (season 2022)")
print(f"Test:  {test_df.count():,} rows (seasons 2023-2024)")

# check target distribution across splits
for name, split_df in [("Train", train_df), ("Val", val_df), ("Test", test_df)]:
    stats = split_df.select("next_season_value_log").describe().toPandas()
    print(f"\n{name} target stats:")
    print(stats.to_string(index=False))

# %% [markdown]
# ## 3. Model Training
#
# For each algorithm we train two variants:
# - **A**: uses `features_a` (no current market value)
# - **B**: uses `features_b` (with current market value)

# %%
from pyspark.ml.regression import LinearRegression, RandomForestRegressor, GBTRegressor
from pyspark.ml.evaluation import RegressionEvaluator
import numpy as np

label_col = "next_season_value_log"

evaluator_rmse = RegressionEvaluator(labelCol=label_col, metricName="rmse")
evaluator_mae = RegressionEvaluator(labelCol=label_col, metricName="mae")
evaluator_r2 = RegressionEvaluator(labelCol=label_col, metricName="r2")

def evaluate_model(model, data, features_col):
    """Train and evaluate a model, return metrics dict."""
    preds = model.transform(data)
    rmse = evaluator_rmse.evaluate(preds)
    mae = evaluator_mae.evaluate(preds)
    r2 = evaluator_r2.evaluate(preds)
    return {"RMSE": round(rmse, 4), "MAE": round(mae, 4), "R2": round(r2, 4)}

results = []

# %% [markdown]
# ### 3a. Linear Regression

# %%
for variant, feat_col in [("A", "features_a"), ("B", "features_b")]:
    lr = LinearRegression(
        featuresCol=feat_col,
        labelCol=label_col,
        maxIter=100,
        regParam=0.01,
        elasticNetParam=0.5  # mix of L1 and L2
    )
    lr_model = lr.fit(train_df)

    # evaluate on val and test
    val_metrics = evaluate_model(lr_model, val_df, feat_col)
    test_metrics = evaluate_model(lr_model, test_df, feat_col)

    print(f"\nLinear Regression (Model {variant}):")
    print(f"  Val  - RMSE: {val_metrics['RMSE']}, MAE: {val_metrics['MAE']}, R2: {val_metrics['R2']}")
    print(f"  Test - RMSE: {test_metrics['RMSE']}, MAE: {test_metrics['MAE']}, R2: {test_metrics['R2']}")

    results.append({
        "Model": f"LinearRegression_{variant}",
        "Val_RMSE": val_metrics["RMSE"], "Val_MAE": val_metrics["MAE"], "Val_R2": val_metrics["R2"],
        "Test_RMSE": test_metrics["RMSE"], "Test_MAE": test_metrics["MAE"], "Test_R2": test_metrics["R2"],
    })

    # save the model for later
    if variant == "A":
        lr_model_a = lr_model
    else:
        lr_model_b = lr_model

# %% [markdown]
# ### 3b. Random Forest

# %%
for variant, feat_col in [("A", "features_a"), ("B", "features_b")]:
    rf = RandomForestRegressor(
        featuresCol=feat_col,
        labelCol=label_col,
        numTrees=100,
        maxDepth=8,
        seed=42
    )
    rf_model = rf.fit(train_df)

    val_metrics = evaluate_model(rf_model, val_df, feat_col)
    test_metrics = evaluate_model(rf_model, test_df, feat_col)

    print(f"\nRandom Forest (Model {variant}):")
    print(f"  Val  - RMSE: {val_metrics['RMSE']}, MAE: {val_metrics['MAE']}, R2: {val_metrics['R2']}")
    print(f"  Test - RMSE: {test_metrics['RMSE']}, MAE: {test_metrics['MAE']}, R2: {test_metrics['R2']}")

    results.append({
        "Model": f"RandomForest_{variant}",
        "Val_RMSE": val_metrics["RMSE"], "Val_MAE": val_metrics["MAE"], "Val_R2": val_metrics["R2"],
        "Test_RMSE": test_metrics["RMSE"], "Test_MAE": test_metrics["MAE"], "Test_R2": test_metrics["R2"],
    })

    if variant == "A":
        rf_model_a = rf_model
    else:
        rf_model_b = rf_model

# %% [markdown]
# ### 3c. Gradient Boosted Trees

# %%
for variant, feat_col in [("A", "features_a"), ("B", "features_b")]:
    gbt = GBTRegressor(
        featuresCol=feat_col,
        labelCol=label_col,
        maxIter=100,
        maxDepth=5,
        stepSize=0.1,
        seed=42
    )
    gbt_model = gbt.fit(train_df)

    val_metrics = evaluate_model(gbt_model, val_df, feat_col)
    test_metrics = evaluate_model(gbt_model, test_df, feat_col)

    print(f"\nGBT (Model {variant}):")
    print(f"  Val  - RMSE: {val_metrics['RMSE']}, MAE: {val_metrics['MAE']}, R2: {val_metrics['R2']}")
    print(f"  Test - RMSE: {test_metrics['RMSE']}, MAE: {test_metrics['MAE']}, R2: {test_metrics['R2']}")

    results.append({
        "Model": f"GBT_{variant}",
        "Val_RMSE": val_metrics["RMSE"], "Val_MAE": val_metrics["MAE"], "Val_R2": val_metrics["R2"],
        "Test_RMSE": test_metrics["RMSE"], "Test_MAE": test_metrics["MAE"], "Test_R2": test_metrics["R2"],
    })

    if variant == "A":
        gbt_model_a = gbt_model
    else:
        gbt_model_b = gbt_model

# %% [markdown]
# ## 4. Results Comparison

# %%
results_df = pd.DataFrame(results)
results_df = results_df.sort_values("Test_RMSE")
print("All Models - Sorted by Test RMSE:\n")
print(results_df.to_string(index=False))

# %%
# best model overall
best = results_df.iloc[0]
print(f"\nBest model: {best['Model']}")
print(f"  Test RMSE: {best['Test_RMSE']}")
print(f"  Test MAE:  {best['Test_MAE']}")
print(f"  Test R2:   {best['Test_R2']}")

# %% [markdown]
# ## 5. Hyperparameter Tuning (Best Model)
#
# We tune the best performing algorithm using CrossValidator.

# %%
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder

# tune GBT (typically the best) on the best feature set
# we use train+val combined for cross-validation, then evaluate on test
train_val_df = train_df.union(val_df)
print(f"Train+Val for CV: {train_val_df.count():,} rows")

# %%
# determine which variant was best
best_model_name = best["Model"]
if "GBT" in best_model_name:
    base_model = GBTRegressor(labelCol=label_col, seed=42)
    param_grid = (
        ParamGridBuilder()
        .addGrid(base_model.maxDepth, [5, 7])
        .addGrid(base_model.maxIter, [80, 120])
        .addGrid(base_model.stepSize, [0.05, 0.1])
        .build()
    )
elif "RandomForest" in best_model_name:
    base_model = RandomForestRegressor(labelCol=label_col, seed=42)
    param_grid = (
        ParamGridBuilder()
        .addGrid(base_model.numTrees, [100, 200])
        .addGrid(base_model.maxDepth, [8, 10])
        .build()
    )
else:
    base_model = LinearRegression(labelCol=label_col, maxIter=100)
    param_grid = (
        ParamGridBuilder()
        .addGrid(base_model.regParam, [0.001, 0.01, 0.1])
        .addGrid(base_model.elasticNetParam, [0.0, 0.5, 1.0])
        .build()
    )

# set the right features column
feat_col = "features_b" if "_B" in best_model_name else "features_a"
base_model.setFeaturesCol(feat_col)

cv = CrossValidator(
    estimator=base_model,
    estimatorParamMaps=param_grid,
    evaluator=RegressionEvaluator(labelCol=label_col, metricName="rmse"),
    numFolds=3,
    seed=42
)

print(f"Tuning {best_model_name} with {len(param_grid)} param combinations, 3 folds...")
cv_model = cv.fit(train_val_df)

# %%
# evaluate tuned model on test
tuned_preds = cv_model.transform(test_df)
tuned_rmse = evaluator_rmse.evaluate(tuned_preds)
tuned_mae = evaluator_mae.evaluate(tuned_preds)
tuned_r2 = evaluator_r2.evaluate(tuned_preds)

print(f"\nTuned {best_model_name}:")
print(f"  Test RMSE: {round(tuned_rmse, 4)}")
print(f"  Test MAE:  {round(tuned_mae, 4)}")
print(f"  Test R2:   {round(tuned_r2, 4)}")

# compare with untuned
print(f"\nImprovement over untuned:")
print(f"  RMSE: {best['Test_RMSE']} -> {round(tuned_rmse, 4)}")
print(f"  R2:   {best['Test_R2']} -> {round(tuned_r2, 4)}")

# %%
# best hyperparameters
best_params = cv_model.bestModel.extractParamMap()
print("\nBest hyperparameters:")
for param, value in best_params.items():
    if param.name in ["maxDepth", "maxIter", "stepSize", "numTrees", "regParam", "elasticNetParam"]:
        print(f"  {param.name}: {value}")

# %% [markdown]
# ## 6. Feature Importance

# %%
# feature importance from tree-based models
feature_names = [
    "total_goals", "total_assists", "total_minutes",
    "total_yellow_cards", "total_red_cards", "num_appearances",
    "goals_per_90", "assists_per_90",
    "age_at_season", "is_prime_age", "height_in_cm",
    "league_index",
    "pos_Attack", "pos_Defender", "pos_Goalkeeper", "pos_Midfield",
    "foot_right", "foot_left", "foot_both",
]
feature_names_b = feature_names + ["current_market_value_log"]

# pick the right feature names based on best model variant
if "_B" in best_model_name:
    feat_names = feature_names_b
else:
    feat_names = feature_names

# get importances from the tuned model (or best tree model)
if hasattr(cv_model.bestModel, "featureImportances"):
    importances = cv_model.bestModel.featureImportances.toArray()
    importance_df = pd.DataFrame({
        "Feature": feat_names[:len(importances)],
        "Importance": importances
    }).sort_values("Importance", ascending=False)

    print("Feature Importances (tuned model):\n")
    print(importance_df.to_string(index=False))

# %% [markdown]
# ## 7. Predicted vs Actual (Test Set)

# %%
# get predictions from tuned model
preds_df = cv_model.transform(test_df).select(
    "player_id", "season",
    "next_season_value_log", "prediction",
    "next_season_value", "current_market_value"
)

# convert back from log scale for interpretability
preds_df = preds_df.withColumn("predicted_value_eur", F.expm1("prediction"))

# show some predictions
print("Sample predictions (test set):")
preds_df.show(10, truncate=False)

# %%
# overall error analysis
preds_pd = preds_df.toPandas()
preds_pd["error"] = preds_pd["predicted_value_eur"] - preds_pd["next_season_value"]
preds_pd["abs_error"] = preds_pd["error"].abs()
preds_pd["pct_error"] = (preds_pd["abs_error"] / preds_pd["next_season_value"] * 100)

print("Error analysis (EUR):")
print(f"  Mean Absolute Error: {preds_pd['abs_error'].mean():,.0f} EUR")
print(f"  Median Absolute Error: {preds_pd['abs_error'].median():,.0f} EUR")
print(f"  Mean % Error: {preds_pd['pct_error'].mean():.1f}%")
print(f"  Median % Error: {preds_pd['pct_error'].median():.1f}%")

# %%
# spot check: well-known players
player_names = spark.read.csv(
    os.path.join(
        __import__("kagglehub").dataset_download("davidcariboo/player-scores"),
        "players.csv"
    ), header=True, inferSchema=True
).select("player_id", "name")

preds_with_names = preds_df.join(player_names, on="player_id", how="left")

print("\nPredictions for well-known players:")
for name in ["Lionel Messi", "Cristiano Ronaldo", "Erling Haaland"]:
    rows = preds_with_names.filter(F.col("name") == name)
    if rows.count() > 0:
        print(f"\n--- {name} ---")
        rows.select("name", "season", "current_market_value",
                    "next_season_value", "predicted_value_eur").show(truncate=False)

# %% [markdown]
# ## 8. Save Final Results

# %%
# save results table
results_path = os.path.join(project_root, "data", "processed", "model_results.csv")
# add tuned model row
tuned_row = {
    "Model": f"{best_model_name}_tuned",
    "Val_RMSE": "-", "Val_MAE": "-", "Val_R2": "-",
    "Test_RMSE": round(tuned_rmse, 4),
    "Test_MAE": round(tuned_mae, 4),
    "Test_R2": round(tuned_r2, 4),
}
full_results = pd.concat([results_df, pd.DataFrame([tuned_row])], ignore_index=True)
full_results.to_csv(results_path, index=False)
print(f"Results saved to {results_path}")
print("\nFinal comparison table:")
print(full_results.to_string(index=False))

# %%
# save predictions for Phase 4 evaluation
preds_path = os.path.join(project_root, "data", "processed", "test_predictions.parquet")
preds_pd.to_parquet(preds_path, index=False)
print(f"Predictions saved to {preds_path}")

# %%
spark.stop()
print("Phase 3 complete.")
