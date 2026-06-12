"""
F1 2026 Melbourne GP Prediction — XGBoost + Monte Carlo

Single XGBoost regressor trained on historical Australia GP data (2021-2025).
Predicts finishing position from grid position, pace, qualifying, and practice
features.  Monte Carlo simulation adds noise to 2026 feature inputs and
re-predicts to derive win / top-3 probabilities and confidence intervals.
"""

import json
import os
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBRegressor

warnings.filterwarnings("ignore", category=FutureWarning)

CORE_FEATURES = [
    "GridPosition",
    "Constructor_enc",
    "GapToBestLap_pct",
    "GapToMeanLap_pct",
    "GapToFP2Best_pct",
    "GapToFP2LongRun_pct",
    "FP2_Laps",
    "Q3_Made",
    "GapToPole_s",
    "TotalPracticeLaps",
]

N_MONTE_CARLO = 2000


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_json(path: str) -> dict:
    if not os.path.exists(path):
        return {}
    with open(path, "r") as f:
        return json.load(f)


def _build_encoders(
    historical_df: pd.DataFrame,
    weekend_2026_df: pd.DataFrame = None,
) -> dict[str, LabelEncoder]:
    all_constructors = set(historical_df["Constructor"].dropna().unique())
    all_drivers = set(historical_df["Driver"].dropna().unique())

    if weekend_2026_df is not None and len(weekend_2026_df) > 0:
        all_constructors.update(weekend_2026_df["Constructor"].dropna().unique())
        all_drivers.update(weekend_2026_df["Driver"].dropna().unique())

    all_constructors.add("Unknown")
    all_drivers.add("Unknown")

    constructor_enc = LabelEncoder()
    constructor_enc.fit(sorted(all_constructors))

    driver_enc = LabelEncoder()
    driver_enc.fit(sorted(all_drivers))

    return {"constructor": constructor_enc, "driver": driver_enc}


def _safe_encode(encoder: LabelEncoder, value: str) -> int:
    try:
        return encoder.transform([value])[0]
    except ValueError:
        return encoder.transform(["Unknown"])[0]


# ---------------------------------------------------------------------------
# Feature preparation (shared by training and 2026 prediction)
# ---------------------------------------------------------------------------

def _prepare_features(df: pd.DataFrame, encoders: dict) -> pd.DataFrame:
    """
    Prepare features for XGBoost.  Pace-related columns are converted from
    absolute seconds to **percentage gap to the session best**, making them
    comparable across circuits and years (Melbourne ~75s vs testing ~92s).
    """
    result = df.copy()
    result["Constructor_enc"] = result["Constructor"].apply(
        lambda x: _safe_encode(encoders["constructor"], x if pd.notna(x) else "Unknown")
    )

    pace_mappings = [
        ("BestLapTime_s", "GapToBestLap_pct"),
        ("MeanLapTime_s", "GapToMeanLap_pct"),
        ("FP2_BestLap_s", "GapToFP2Best_pct"),
        ("FP2_LongRunPace_s", "GapToFP2LongRun_pct"),
    ]

    for year in result["Year"].unique():
        mask = result["Year"] == year
        for raw_col, pct_col in pace_mappings:
            if raw_col in result.columns:
                session_vals = pd.to_numeric(result.loc[mask, raw_col], errors="coerce")
                session_best = session_vals.min()
                if pd.notna(session_best) and session_best > 0:
                    result.loc[mask, pct_col] = (
                        (session_vals - session_best) / session_best * 100.0
                    )
                else:
                    result.loc[mask, pct_col] = np.nan

    for col in CORE_FEATURES:
        if col not in result.columns:
            result[col] = np.nan
    return result


# ---------------------------------------------------------------------------
# XGBoost training
# ---------------------------------------------------------------------------

def _train_xgboost(historical_df: pd.DataFrame, encoders: dict) -> tuple:
    train_df = _prepare_features(historical_df, encoders)

    valid_mask = train_df["Position"].notna()
    train_df = train_df[valid_mask].copy()

    available = [c for c in CORE_FEATURES if c in train_df.columns]
    for col in available:
        train_df[col] = pd.to_numeric(train_df[col], errors="coerce")

    y = train_df["Position"].astype(float)
    X = train_df[available].copy()
    col_medians = X.median()
    X = X.fillna(col_medians)

    model = XGBRegressor(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.08,
        min_child_weight=5,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.5,
        reg_lambda=1.5,
        gamma=0.1,
        random_state=42,
        n_jobs=-1,
        verbosity=0,
    )

    cv = RepeatedKFold(n_splits=min(5, len(X)), n_repeats=3, random_state=42)
    cv_scores = cross_val_score(model, X, y, cv=cv, scoring="neg_mean_absolute_error")
    print(f"  [XGBoost] CV MAE: {-cv_scores.mean():.3f} (+/- {cv_scores.std():.3f})")

    model.fit(X, y)
    train_preds = model.predict(X)
    print(f"  [XGBoost] Train MAE: {np.mean(np.abs(train_preds - y)):.3f}")

    importances = pd.Series(model.feature_importances_, index=available)
    importances = importances.sort_values(ascending=False)
    print(f"  [XGBoost] Feature importances:")
    for feat, imp in importances.items():
        print(f"    {feat:<22s} {imp:.4f}")

    return model, available, col_medians


# ---------------------------------------------------------------------------
# Build 2026 prediction rows from real weekend data (FP + Qualifying)
# ---------------------------------------------------------------------------

def _build_2026_rows_from_weekend(
    weekend_df: pd.DataFrame,
    encoders: dict,
    col_medians: pd.Series,
) -> pd.DataFrame:
    """
    Build 2026 feature rows from real race weekend data (qualifying + practice).
    The weekend_df already has the UNIFIED_COLUMNS schema from data_loader,
    so we just run _prepare_features (to compute _pct columns and Constructor_enc),
    then fill any remaining NaNs with historical medians.
    """
    pred_df = _prepare_features(weekend_df, encoders)

    for col in CORE_FEATURES:
        if col in pred_df.columns and col in col_medians.index:
            pred_df[col] = pred_df[col].fillna(col_medians[col])
        elif col not in pred_df.columns:
            pred_df[col] = col_medians.get(col, 0.0)

    return pred_df


# ---------------------------------------------------------------------------
# Monte Carlo simulation
# ---------------------------------------------------------------------------

def _monte_carlo_simulate(
    model: XGBRegressor,
    feature_cols: list[str],
    col_medians: pd.Series,
    pred_df: pd.DataFrame,
    n_simulations: int = N_MONTE_CARLO,
) -> tuple[pd.DataFrame, np.ndarray]:
    """
    Run Monte Carlo simulation by perturbing 2026 features and re-predicting.

    Noise is added to pace-related features (the ones with real uncertainty due
    to sandbagging, fuel loads, tire compounds, and regulation unknowns) and to
    grid position (qualifying outcome is uncertain).  The model re-predicts
    finishing position for each noisy sample, then drivers are re-ranked.
    """
    rng = np.random.default_rng(42)
    n_drivers = len(pred_df)

    X_base = pred_df[feature_cols].copy()
    for col in feature_cols:
        X_base[col] = pd.to_numeric(X_base[col], errors="coerce")
    X_base = X_base.fillna(col_medians)

    base_preds = model.predict(X_base)

    pace_cols = [c for c in ["GapToBestLap_pct", "GapToMeanLap_pct",
                              "GapToFP2Best_pct", "GapToFP2LongRun_pct"] if c in feature_cols]
    grid_col = "GridPosition" if "GridPosition" in feature_cols else None
    gap_col = "GapToPole_s" if "GapToPole_s" in feature_cols else None

    all_positions = np.zeros((n_simulations, n_drivers))

    for sim in range(n_simulations):
        X_noisy = X_base.copy()

        for col in pace_cols:
            col_std = X_noisy[col].std()
            noise_std = max(col_std * 0.15, 0.05)
            X_noisy[col] = X_noisy[col] + rng.normal(0, noise_std, n_drivers)

        if grid_col:
            grid_noise = rng.normal(0, 1.5, n_drivers)
            X_noisy[grid_col] = np.clip(X_noisy[grid_col] + grid_noise, 1, 20)

        if gap_col:
            gap_noise_std = X_noisy[gap_col].std() * 0.05 + 0.15
            X_noisy[gap_col] = X_noisy[gap_col] + rng.normal(0, gap_noise_std, n_drivers)

        noisy_preds = model.predict(X_noisy)
        sim_ranks = noisy_preds.argsort().argsort() + 1.0
        all_positions[sim] = sim_ranks

    result_df = pred_df.copy()
    result_df["XGB_Predicted_Position"] = base_preds
    det_ranks = base_preds.argsort().argsort() + 1.0
    result_df["Deterministic_Rank"] = det_ranks

    result_df["MC_Mean_Position"] = all_positions.mean(axis=0)
    result_df["MC_Std"] = all_positions.std(axis=0)
    result_df["MC_P5_Position"] = np.percentile(all_positions, 5, axis=0)
    result_df["MC_P95_Position"] = np.percentile(all_positions, 95, axis=0)

    win_counts = (all_positions == 1).sum(axis=0)
    result_df["Win_Probability"] = win_counts / n_simulations

    podium_counts = (all_positions <= 3).sum(axis=0)
    result_df["Podium_Probability"] = podium_counts / n_simulations

    points_counts = (all_positions <= 10).sum(axis=0)
    result_df["Points_Probability"] = points_counts / n_simulations

    result_df = result_df.sort_values("MC_Mean_Position").reset_index(drop=True)
    result_df["Predicted_Rank"] = range(1, n_drivers + 1)

    return result_df, all_positions


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def train_model(
    historical_df: pd.DataFrame,
    weekend_2026_df: pd.DataFrame = None,
    output_dir: str = ".",
) -> dict:
    """
    Train XGBoost on historical data, build 2026 feature rows from real
    race weekend data, predict, and run Monte Carlo simulation.

    Returns a dict of artifacts: model, result_df, mc_positions, etc.
    """
    encoders = _build_encoders(historical_df, weekend_2026_df)

    print("\n  --- Training XGBoost on historical Australia GP data ---")
    xgb_model, feature_cols, col_medians = _train_xgboost(historical_df, encoders)

    if weekend_2026_df is None or len(weekend_2026_df) == 0:
        print("  [WARN] No 2026 weekend data provided — skipping prediction")
        return {"model": xgb_model, "feature_cols": feature_cols,
                "col_medians": col_medians.to_dict(), "encoders": encoders}

    print(f"\n  --- Building 2026 prediction rows from real weekend data ---")
    pred_df = _build_2026_rows_from_weekend(weekend_2026_df, encoders, col_medians)
    print(f"  {len(pred_df)} drivers built for prediction")

    print(f"\n  --- Monte Carlo Simulation ({N_MONTE_CARLO} runs) ---")
    result_df, mc_positions = _monte_carlo_simulate(
        xgb_model, feature_cols, col_medians, pred_df,
    )

    artifacts = {
        "model": xgb_model,
        "feature_cols": feature_cols,
        "col_medians": col_medians.to_dict() if hasattr(col_medians, "to_dict") else dict(col_medians),
        "encoders": encoders,
        "result_df": result_df,
        "mc_positions": mc_positions,
    }

    model_path = os.path.join(output_dir, "model.joblib")
    joblib.dump(artifacts, model_path)
    print(f"  Model artifacts saved to {model_path}")

    return artifacts
