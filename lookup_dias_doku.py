import pandas as pd
import os
import kagglehub

project_root = r"d:\big data project\football-player-market-analyzer"
preds_path = os.path.join(project_root, "data", "processed", "test_predictions.parquet")
preds_df = pd.read_parquet(preds_path)

players_path = os.path.join(kagglehub.dataset_download("davidcariboo/player-scores"), "players.csv")
players_df = pd.read_csv(players_path)[["player_id", "name"]]
merged = preds_df.merge(players_df, on="player_id", how="left")

search_names = ["Rúben Dias", "Jérémy Doku"]
for partial_name in search_names:
    res = merged[merged['name'].str.contains(partial_name.split(' ')[-1], case=False, na=False)]
    if not res.empty:
        print(f"\n--- Matches for '{partial_name}' ---")
        print(res[["name", "season", "current_market_value", "next_season_value", "predicted_value_eur"]].to_string(index=False))
