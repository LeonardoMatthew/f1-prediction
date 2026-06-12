# F1 2026 Fully Automated Race Predictor

A fully automated Formula 1 race prediction pipeline for the 2026 season. Runs with **one command**:

```bash
python main.py
```

No manual input. No hardcoded results. No hardcoded driver lists or grid positions. Everything is fetched, processed, trained, and predicted automatically.

## Features

- **Auto-detection**: Detects current F1 round and session status from FastF1 schedule
- **Auto-fetch**: Fetches all available session data (FP1, FP2, FP3, Qualifying, Race) via FastF1
- **Historical data**: Ergast API for 2023–2025 seasons (cached for 2026 regulation reset)
- **Feature engineering**: 40+ features from qualifying, practice, sprint, rolling 2026, historical, circuit
- **Adaptive model**: LightGBM (<3 races) → XGB+LGBM (3–8) → Full stacking (8+)
- **Prediction**: Outputs ranked finishing order after qualifying
- **Evaluation**: Auto-scores predictions after each race

## Requirements

```bash
pip install -r requirements.txt
```

## Usage

```bash
# Run full pipeline (fetch, build, train, predict)
python main.py

# Streamlit dashboard
streamlit run app/streamlit_app.py
```

## Pipeline Steps

1. **Scheduler**: Detect current round and which sessions have finished
2. **Fetcher**: Fetch FastF1 session data + Ergast historical data
3. **Feature engineering**: Build features from all available data
4. **Model**: Train or update model with sample weights
5. **Predict**: Generate prediction if qualifying is done
6. **Evaluate**: Score last prediction if previous race is done

## Directory Structure

```
├── main.py                 # Single entry point
├── config.py               # All settings
├── data/
│   ├── cache/              # FastF1 cache
│   ├── raw/sessions/       # Per-session CSVs
│   ├── raw/ergast/         # Historical API data
│   └── processed/          # features_master.csv
├── src/
│   ├── scheduler.py        # Round + session detection
│   ├── fetcher.py          # FastF1 + Ergast fetching
│   ├── feature_engineering.py
│   ├── model.py
│   ├── predict.py
│   ├── evaluate.py
│   └── utils.py
├── models/                 # best_model.pkl, scaler.pkl
├── predictions/            # round_XX_prediction.json
└── app/streamlit_app.py   # Dashboard
```

## 2026 Regulation Reset

The 2026 season is treated as a regulation reset (new chassis, active aero, 50/50 hybrid). Historical data from 2023–2025 is used as a weak prior with low sample weights:

- 2026: 1.00
- 2025: 0.25
- 2024: 0.10
- 2023: 0.05

## Accuracy Expectations

- **Round 1–3**: ~55–65% top-3 accuracy | LOW CONFIDENCE
- **Round 4–8**: ~68–75% | MEDIUM CONFIDENCE
- **Round 9–14**: ~75–82% | GOOD CONFIDENCE
- **Round 15–24**: ~82–90% | HIGH CONFIDENCE

The model improves each round as more 2026 data accumulates.

## API Notes

- **FastF1**: Requires internet. Cache enabled at `./data/cache`
- **Ergast**: Uses api.jolpi.ca (Ergast replacement). Retries 5x with 10s sleep for unstable connections
