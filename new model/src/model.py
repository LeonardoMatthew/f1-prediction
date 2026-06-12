"""
F1 2026 Race Predictor — Model training.
LightGBM / XGBoost / Stacking ensemble. Sample weights by season.
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import joblib
import numpy as np
import pandas as pd

import config


def load_training_data(current_round: int) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, np.ndarray, pd.DataFrame]:
    """
    Load features_master.csv. Split by round:
    - Train: 2026 rounds 1..current_round-1 (completed) + historical 2023-2025
    - Predict: current_round rows (no target)
    Assign sample_weight from SEASON_WEIGHTS.
    Returns: X_train, y_train, X_predict, sample_weights, predict_ids, train_df
    """
    fp = Path(config.PROCESSED_DATA_DIR) / "features_master.csv"
    if not fp.exists():
        raise FileNotFoundError(f"Features not found: {fp}. Run feature_engineering first.")

    df = pd.read_csv(fp)
    if df.empty:
        raise ValueError("Features dataframe is empty")

    # Ensure required columns
    target_col = config.TARGET_COLUMN
    exclude_cols = [
        "year", "round", "driver_id", "constructor_id", "circuit_id",
        target_col, "points_scored",
    ]
    feature_cols = [c for c in df.columns if c not in exclude_cols and pd.api.types.is_numeric_dtype(df[c])]

    if not feature_cols:
        feature_cols = [c for c in df.columns if c not in exclude_cols]

    # STRICT: only train on rounds completed before current round
    season_2026_train = df[
        (df["year"] == config.CURRENT_SEASON) & (df["round"] < current_round)
    ]
    historical_train = df[df["year"] < config.CURRENT_SEASON]
    train_df = pd.concat([season_2026_train, historical_train], ignore_index=True)
    train_df = train_df.dropna(subset=[target_col], how="all")
    if target_col not in train_df.columns:
        train_df[target_col] = np.nan
    train_df = train_df[train_df[target_col].notna()]

    # Predict: current_round
    predict_df = df[(df["year"] == config.CURRENT_SEASON) & (df["round"] == current_round)]

    X_train = train_df[feature_cols].fillna(train_df[feature_cols].median())
    y_train = train_df[target_col].astype(float)

    weights = np.array([config.SEASON_WEIGHTS.get(int(y), 0.05) for y in train_df["year"]])

    X_predict = predict_df[feature_cols].fillna(predict_df[feature_cols].median()) if not predict_df.empty else pd.DataFrame()
    predict_ids = predict_df["driver_id"].values if not predict_df.empty else np.array([])

    return X_train, y_train, X_predict, weights, predict_ids, train_df


def should_run_tuning(current_round: int, completed_2026_races: int) -> bool:
    """
    Decide whether to run Optuna tuning this round.
    Rules:
    - Never tune if fewer than 3 completed 2026 races (not enough data)
    - Always tune on round 3 (first time enough data exists)
    - After round 3, tune every 3 rounds (round 6, 9, 12, 15, 18, 21, 24)
    - Always tune if best_params.json does not exist yet
    """
    import os
    if completed_2026_races < 3:
        return False
    if not os.path.exists(Path(config.MODELS_DIR) / "best_params.json"):
        return True
    if completed_2026_races == 3:
        return True
    if current_round % 3 == 0:
        return True
    return False


def auto_tune(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    weights: np.ndarray,
    n_trials: int = 50,
) -> Dict[str, Any]:
    """
    Run Optuna to find best XGBoost hyperparameters.
    Use TimeSeriesSplit(n_splits=3) for cross validation.
    Optimize for RMSE (minimize).
    """
    import optuna
    from sklearn.model_selection import TimeSeriesSplit, cross_val_score
    from sklearn.metrics import mean_squared_error
    from xgboost import XGBRegressor

    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 500),
            "max_depth": trial.suggest_int("max_depth", 3, 8),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 0.0, 10.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.0, 10.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
        }
        model = XGBRegressor(**params, random_state=config.RANDOM_STATE, n_jobs=-1)
        cv = TimeSeriesSplit(n_splits=3)
        scores = cross_val_score(
            model, X_train, y_train, cv=cv,
            scoring="neg_root_mean_squared_error",
        )
        return -scores.mean()

    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
    best = study.best_params
    best_score = study.best_value

    Path(config.MODELS_DIR).mkdir(parents=True, exist_ok=True)
    with open(Path(config.MODELS_DIR) / "best_params.json", "w") as f:
        json.dump(best, f, indent=2)

    logging.info("AUTO-TUNE COMPLETE: Best RMSE = %.4f", best_score)
    logging.info("Best params: %s", best)
    return best


def load_best_params() -> Dict[str, Any]:
    """
    Load params from models/best_params.json if it exists.
    If it does not exist, return default params.
    """
    best_path = Path(config.MODELS_DIR) / "best_params.json"
    if best_path.exists():
        with open(best_path) as f:
            return json.load(f)
    return {
        "n_estimators": 300,
        "max_depth": 5,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.1,
        "reg_lambda": 1.0,
        "min_child_weight": 3,
    }


def auto_select_features(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    weights: np.ndarray,
    current_round: int,
    completed_2026_races: int,
) -> list:
    """
    Automatically drop features that hurt model accuracy.
    Only run when 5+ completed 2026 races exist.
    """
    if completed_2026_races < 5:
        logging.info("Feature selection skipped — need 5+ races of 2026 data")
        return list(X_train.columns)

    from lightgbm import LGBMRegressor

    lgbm = LGBMRegressor(n_estimators=200, random_state=config.RANDOM_STATE, verbose=-1)
    lgbm.fit(X_train, y_train, sample_weight=weights)

    importances = pd.Series(lgbm.feature_importances_, index=X_train.columns)

    # Drop zero importance features immediately
    zero_importance = importances[importances == 0].index.tolist()
    if zero_importance:
        logging.info("Dropping zero-importance features: %s", zero_importance)

    selected = importances[importances > 0].index.tolist()
    if not selected:
        selected = list(X_train.columns)  # fallback if all zero

    Path(config.MODELS_DIR).mkdir(parents=True, exist_ok=True)
    with open(Path(config.MODELS_DIR) / "selected_features.json", "w") as f:
        json.dump(selected, f, indent=2)

    logging.info("Feature selection: kept %d/%d features", len(selected), len(X_train.columns))
    return selected


def save_if_better(
    new_model: Any,
    new_rmse: float,
    X_val: pd.DataFrame,
    y_val: pd.Series,
) -> bool:
    """
    Load existing best_model.pkl if it exists.
    Score it on the same validation set.
    Only replace with new model if new RMSE is lower.
    """
    from sklearn.metrics import mean_squared_error

    model_path = Path(config.MODELS_DIR) / "best_model.pkl"
    if not model_path.exists():
        Path(config.MODELS_DIR).mkdir(parents=True, exist_ok=True)
        joblib.dump(new_model, model_path)
        logging.info("First model saved.")
        return True

    try:
        old_model = joblib.load(model_path)
        old_pred = old_model.predict(X_val)
        old_rmse = float(np.sqrt(mean_squared_error(y_val, old_pred)))
    except (ValueError, TypeError) as e:
        # Old model has incompatible features (e.g. different pipeline)
        logging.info("Previous model incompatible with current features: %s", str(e)[:80])
        logging.info("Replacing with new model.")
        joblib.dump(new_model, model_path)
        return True

    new_pred = new_model.predict(X_val)
    new_rmse_val = float(np.sqrt(mean_squared_error(y_val, new_pred)))

    logging.info("Previous model RMSE: %.4f", old_rmse)
    logging.info("New model RMSE:      %.4f", new_rmse_val)

    if new_rmse_val < old_rmse:
        joblib.dump(new_model, model_path)
        logging.info("Result: IMPROVED — saving new model ✅")
        return True
    else:
        logging.info("Result: NO IMPROVEMENT — keeping old model ⚠️")
        return False


def build_baseline(X_train: pd.DataFrame, y_train: pd.Series, weights: np.ndarray) -> Any:
    """Ridge baseline."""
    from sklearn.linear_model import Ridge
    model = Ridge(alpha=1.0)
    model.fit(X_train, y_train, sample_weight=weights)
    return model


def build_xgb(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    weights: np.ndarray,
    params: Optional[Dict[str, Any]] = None,
) -> Any:
    """XGBoost model. Accepts optional params dict to override defaults."""
    from xgboost import XGBRegressor
    defaults = {
        "n_estimators": 300,
        "max_depth": 5,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.1,
        "reg_lambda": 1.0,
        "min_child_weight": 3,
    }
    if params:
        defaults.update(params)
    model = XGBRegressor(**defaults, random_state=config.RANDOM_STATE, n_jobs=-1)
    model.fit(X_train, y_train, sample_weight=weights)
    return model


def build_lgbm(X_train: pd.DataFrame, y_train: pd.Series, weights: np.ndarray) -> Any:
    """LightGBM model."""
    from lightgbm import LGBMRegressor
    model = LGBMRegressor(
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=31,
        random_state=config.RANDOM_STATE,
        n_jobs=-1,
        verbose=-1,
    )
    model.fit(X_train, y_train, sample_weight=weights)
    return model


def build_stacking_ensemble(X_train: pd.DataFrame, y_train: pd.Series, weights: np.ndarray) -> Any:
    """Full stacking ensemble."""
    from sklearn.ensemble import StackingRegressor, RandomForestRegressor, GradientBoostingRegressor
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import KFold
    from xgboost import XGBRegressor
    from lightgbm import LGBMRegressor

    estimators = [
        ("xgb", XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=5, random_state=config.RANDOM_STATE)),
        ("lgbm", LGBMRegressor(n_estimators=300, learning_rate=0.05, random_state=config.RANDOM_STATE, verbose=-1)),
        ("rf", RandomForestRegressor(n_estimators=200, max_depth=8, random_state=config.RANDOM_STATE)),
        ("gbm", GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, random_state=config.RANDOM_STATE)),
    ]
    n_splits = min(3, max(2, len(X_train) // 5))
    stack = StackingRegressor(
        estimators=estimators,
        final_estimator=Ridge(),
        cv=KFold(n_splits=n_splits, shuffle=False),
        n_jobs=-1,
    )
    stack.fit(X_train, y_train, sample_weight=weights)
    return stack


def train(current_round: int) -> Optional[Any]:
    """
    Train model with self-improvement: incremental retraining, auto-tuning,
    feature selection, and model comparison (save only if better).
    """
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import mean_squared_error

    try:
        X_train, y_train, X_predict, weights, _, train_df = load_training_data(current_round)
    except (FileNotFoundError, ValueError) as e:
        logging.warning("Cannot train: %s", e)
        return None

    if X_train.empty or len(y_train) == 0:
        logging.warning("No training data available")
        return None

    df = pd.read_csv(Path(config.PROCESSED_DATA_DIR) / "features_master.csv")
    completed_2026_races = len(
        df[(df["year"] == config.CURRENT_SEASON) & (df["round"] < current_round)]["round"].unique()
    )

    # Level 1: Debug prints for retraining verification
    training_rounds = sorted(
        df[(df["year"] == config.CURRENT_SEASON) & (df["round"] < current_round)]["round"].unique().tolist()
    )
    logging.info("Training on rounds: %s", training_rounds)
    logging.info("Total training rows: %d", len(X_train))

    # Temporal 80/20 train/val split for save_if_better
    train_df_sorted = train_df.sort_values(["year", "round"]).reset_index(drop=True)
    n_val = max(1, int(len(train_df_sorted) * 0.2))
    val_idx = train_df_sorted.index[-n_val:].tolist()
    train_idx = train_df_sorted.index[:-n_val].tolist()

    X_train_split = X_train.loc[train_idx].copy()
    y_train_split = y_train.loc[train_idx]
    weights_split = weights[train_idx]
    X_val = X_train.loc[val_idx].copy()
    y_val = y_train.loc[val_idx]

    # Clean and scale (before feature selection - we'll re-apply after)
    X_train_work = X_train_split.fillna(0).replace([np.inf, -np.inf], 0)
    X_val_work = X_val.fillna(0).replace([np.inf, -np.inf], 0)

    # Level 3: Auto feature selection (runs on full train data for importance)
    X_train_full = X_train.fillna(0).replace([np.inf, -np.inf], 0)
    selected_features = auto_select_features(
        X_train_full, y_train, weights, current_round, completed_2026_races
    )
    X_train_work = X_train_work[[c for c in selected_features if c in X_train_work.columns]]
    X_val_work = X_val_work[[c for c in selected_features if c in X_val_work.columns]]

    # Ensure we have the same columns (fill missing with 0)
    for c in selected_features:
        if c not in X_train_work.columns:
            X_train_work[c] = 0
        if c not in X_val_work.columns:
            X_val_work[c] = 0
    X_train_work = X_train_work[selected_features]
    X_val_work = X_val_work[selected_features]

    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train_work),
        columns=X_train_work.columns,
        index=X_train_work.index,
    ).fillna(0)
    X_val_scaled = pd.DataFrame(
        scaler.transform(X_val_work),
        columns=X_val_work.columns,
        index=X_val_work.index,
    ).fillna(0)

    # Level 2: Optuna tuning or load best params
    if completed_2026_races < 3:
        logging.info("Round %d: Auto-tuning skipped — need 3+ races", current_round)
    if should_run_tuning(current_round, completed_2026_races):
        logging.info("Round %d: Running auto-tuning...", current_round)
        best_params = auto_tune(X_train_scaled, y_train_split, weights_split, n_trials=50)
    else:
        best_params = load_best_params()
        if (Path(config.MODELS_DIR) / "best_params.json").exists():
            logging.info("Round %d: Using saved params from best_params.json", current_round)
        else:
            logging.info("Round %d: Using default params (best_params.json not found)", current_round)

    # Build XGB model on FULL training data (validation split is for comparison only)
    X_train_full_work = X_train.reindex(columns=selected_features).fillna(0).replace([np.inf, -np.inf], 0)
    scaler_full = StandardScaler()
    X_train_full_scaled = pd.DataFrame(
        scaler_full.fit_transform(X_train_full_work),
        columns=X_train_full_work.columns,
        index=X_train_full_work.index,
    ).fillna(0)
    X_val_scaled = pd.DataFrame(
        scaler_full.transform(X_val_work),
        columns=X_val_work.columns,
        index=X_val_work.index,
    ).fillna(0)
    scaler = scaler_full
    model = build_xgb(X_train_full_scaled, y_train, weights, params=best_params)
    model_type = "XGBoost"

    # Compute new model RMSE on validation set
    new_rmse = float(np.sqrt(mean_squared_error(y_val, model.predict(X_val_scaled))))

    # Level 4: Save only if better
    Path(config.MODELS_DIR).mkdir(parents=True, exist_ok=True)
    if save_if_better(model, new_rmse, X_val_scaled, y_val):
        joblib.dump(scaler, Path(config.MODELS_DIR) / "scaler.pkl")
        with open(Path(config.MODELS_DIR) / "feature_names.json", "w") as f:
            json.dump(selected_features, f, indent=2)

    # Feature importance
    if hasattr(model, "feature_importances_"):
        imp = pd.Series(
            model.feature_importances_, index=X_train_full_scaled.columns
        ).sort_values(ascending=False)
        logging.info("Top 10 feature importance:\n%s", imp.head(10).to_string())
    else:
        logging.info("Feature importance not available for this model type")

    # Training log (always append)
    log_path = Path(config.MODELS_DIR) / "training_log.json"
    log_data = []
    if log_path.exists():
        with open(log_path) as f:
            log_data = json.load(f)
    log_data.append({
        "round": current_round,
        "model_type": model_type,
        "completed_2026_races": completed_2026_races,
        "train_samples": len(X_train),
    })
    with open(log_path, "w") as f:
        json.dump(log_data, f, indent=2)

    logging.info("Model trained: %s, %d 2026 races", model_type, completed_2026_races)
    return model
