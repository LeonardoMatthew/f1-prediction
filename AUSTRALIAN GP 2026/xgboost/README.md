# F1 2026 Australian GP — XGBoost-Only Top 3 Predictor

Predicts the top 3 finishers of the 2026 Australian Grand Prix using a single XGBoost regressor trained on historical Melbourne race data (2022-2025), with real race weekend data (FP1/FP2/FP3 + Qualifying) as 2026 input features.

No Monte Carlo simulation — deterministic prediction only.

## How to Run

```bash
cd "AUSTRALIAN GP 2026/xgboost"
python main.py
```

Or from the project root:

```bash
python "AUSTRALIAN GP 2026/xgboost/main.py"
```

## How It Works

1. Loads historical Australia GP results (2022-2025) via fastf1
2. Loads 2026 Melbourne race weekend data (practice + qualifying) via fastf1
3. Trains XGBoost on historical data: grid position + pace gaps + practice data -> finishing position
4. Predicts 2026 finishing positions using real weekend features
5. Outputs top 3 by predicted position

## Dependencies

Uses the parent project's `data_loader.py` and shared `cache/` directory. Install from the parent project root:

```bash
pip install -r requirements.txt
```

## Output

- Console: top 3 predicted finishers with XGBoost predicted position
- `top3_predictions.csv`: Rank, Driver, Constructor, XGB_Predicted_Position
