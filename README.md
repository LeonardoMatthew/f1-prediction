# F1 Race Outcome Predictor (2026)

Predicts Formula 1 race results, starting with the 2026 Australian GP
(Melbourne): win probability and finishing-position distribution per driver.
Data via FastF1; scikit-learn model with 2026 regulation-change features.

## Outputs
- `melbourne_2026_predictions.csv` - predicted finishing order
- `melbourne_2026_win_probability.png` / `_position_distribution.png` - charts

## Run
```bash
pip install -r requirements.txt
python main.py        # train + predict
python predict.py     # predict with the saved model
```

How the model works: `MODEL_EXPLANATION.md`.
Note: the FastF1 `cache/` (several GB) and trained `.joblib` are gitignored;
first run re-downloads data and retrains.
