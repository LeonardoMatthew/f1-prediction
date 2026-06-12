"""
F1 2026 Race Predictor — Configuration
All settings. No hardcoded race data, driver names, or grid positions.
"""

import os

# Paths
FASTF1_CACHE_DIR = "./data/cache"
RAW_DATA_DIR = "./data/raw"
PROCESSED_DATA_DIR = "./data/processed"
MODELS_DIR = "./models"
PREDICTIONS_DIR = "./predictions"
LOGS_DIR = "./logs"

# Target and encoding
TARGET_COLUMN = "final_position"
DNF_POSITION = 22
DNS_POSITION = 23
RANDOM_STATE = 42

# API settings (important for China connections)
API_TIMEOUT = 30
API_RETRIES = 5
API_RETRY_SLEEP = 10

# Season
CURRENT_SEASON = 2026
ERGAST_BASE_URL = "https://api.jolpi.ca/ergast/f1"

# Season weights for hybrid training (2026 regulation reset)
SEASON_WEIGHTS = {
    2026: 1.00,
    2025: 0.25,
    2024: 0.10,
    2023: 0.05,
}
HISTORICAL_SEASONS = [2023, 2024, 2025]

# Street circuits (circuit_id or location names) — FastF1 has no explicit flag
STREET_CIRCUITS = {
    "monaco", "monte_carlo", "monaco",
    "singapore", "marina_bay",
    "jeddah", "jedda",
    "miami",
    "vegas", "las_vegas",
    "baku", "bakı",
    "albert_park", "melbourne",
    "montreal", "gilles_villeneuve",
    "sochi",
    "portimao",  # sometimes considered street-like
}

# DO NOT hardcode any race results, driver names, or grid positions here.
# All of that comes from FastF1 and Ergast automatically.
