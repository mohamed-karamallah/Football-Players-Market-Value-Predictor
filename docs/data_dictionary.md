# Data Dictionary — Football Player Market Value Prediction
**CMPS451 Big Data | Team 22 | Prepared by: Mahmoud Attia**

---

## 1. `players.csv`
Core player profile table. One row per player.

| Column | Type | Description | Missing? | Notes |
|--------|------|-------------|----------|-------|
| `player_id` | int | Unique player identifier | None | Primary key |
| `first_name` | str | First name | ~15% | Some players have single-name entries |
| `last_name` | str | Last name | ~15% | — |
| `name` | str | Full display name | None | Use this for display |
| `last_season` | int | Last active season year | Low | — |
| `current_club_id` | int | Club ID at time of export | Low | — |
| `player_club_domestic_competition_id` | str | Domestic league ID | Low | — |
| `country_of_birth` | str | Country where player was born | ~5% | — |
| `city_of_birth` | str | City of birth | ~10% | — |
| `country_of_citizenship` | str | Nationality | ~2% | Use for nationality feature |
| `date_of_birth` | date | Birth date | ~1% | Parse → compute age |
| `position` | str | General position (Attack/Midfield/Defender/Goalkeeper) | ~3% | One-hot encode |
| `sub_position` | str | Specific position (Centre-Forward, etc.) | ~3% | More granular than position |
| `foot` | str | Preferred foot (left/right/both) | **~30%** | ⚠️ High missingness — impute or drop |
| `height_in_cm` | float | Height in centimetres | **~25%** | ⚠️ High missingness — median impute |
| `market_value_in_eur` | float | Current market value in EUR | ~15% | Use `player_valuations` for time-series |
| `highest_market_value_in_eur` | float | Historical peak market value | ~15% | Useful feature for Ashraf's phase |

---

## 2. `appearances.csv`
Per-match statistics. One row per player per match appearance.

| Column | Type | Description | Missing? | Notes |
|--------|------|-------------|----------|-------|
| `appearance_id` | str | Unique appearance identifier | None | Primary key |
| `game_id` | int | Match ID | None | Join with `games.csv` if needed |
| `player_id` | int | Player ID | None | FK → `players.player_id` |
| `player_club_id` | int | Club at time of match | Low | — |
| `player_current_club_id` | int | Current club (at export time) | Low | — |
| `date` | date | Match date | None | Parse → assign to football season |
| `player_name` | str | Player name (denormalised) | None | — |
| `competition_id` | str | Competition identifier | None | Filter to top leagues if needed |
| `yellow_cards` | int | Yellow cards in match | None | Aggregate per season |
| `red_cards` | int | Red cards in match | None | Aggregate per season |
| `goals` | int | Goals scored in match | None | Aggregate per season |
| `assists` | int | Assists in match | None | Aggregate per season |
| `minutes_played` | int | Minutes played in match | None | Aggregate per season |

> **Aggregation note for Ashraf:** Group by `player_id` + football season (Aug–May) to get seasonal stats for the feature matrix.

---

## 3. `player_valuations.csv`
Historical market value snapshots. Multiple rows per player over time.

| Column | Type | Description | Missing? | Notes |
|--------|------|-------------|----------|-------|
| `player_id` | int | Player ID | None | FK → `players.player_id` |
| `date` | date | Valuation date | None | Parse to datetime |
| `market_value_in_eur` | float | Valuation in EUR at that date | Low | **Target variable** |
| `current_club_id` | int | Club at time of valuation | Low | — |
| `player_club_domestic_competition_id` | str | League at time of valuation | Low | — |

> **Target variable construction for Ashraf:**
> Map Season N aggregated stats → Season N+1 market value. Sort by date, assign season labels, then shift valuation forward by one season per player.

---

## Missing Value Summary

| Table | Column | Missing Rate | Recommendation |
|-------|--------|-------------|----------------|
| players | `foot` | ~30% | Median/mode impute or drop |
| players | `height_in_cm` | ~25% | Median impute per position group |
| players | `country_of_birth` / `city_of_birth` | ~5-10% | Drop column or use `country_of_citizenship` |
| players | `market_value_in_eur` | ~15% | Use `player_valuations` table instead |
| appearances | All stats | <1% | Safe to drop null rows |
| player_valuations | `market_value_in_eur` | <5% | Drop rows with null target |

---

## Key Observations (from EDA)
- **Market Value is highly right-skewed** → apply `log1p` transform before regression
- **Attackers** have the highest median market values
- **Player prime years** for value: ages 22–27
- **Goals, assists, minutes played** correlate positively with market value
- **Red/yellow cards** show slight negative correlation
- **Market values inflated significantly post-2015**, peaked ~2022
