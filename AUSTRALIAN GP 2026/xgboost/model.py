"""
F1 2026 Melbourne GP — XGBoost-Only Predictor

Single XGBoost regressor trained on historical Australia GP data (2022-2025).
Predicts finishing position from grid position, pace, qualifying, and practice
features. No Monte Carlo — deterministic prediction only.
"""

import warnings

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


def _safe_encode(encoder: LabelEncoder, value: str) -> int:
    try:
        return encoder.transform([value])[0]
    except ValueError:
        return encoder.transform(["Unknown"])[0]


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


def _prepare_features(df: pd.DataFrame, encoders: dict) -> pd.DataFrame:
    """
    Convert absolute lap times to percentage gaps to session best,
    making features comparable across years with different car speeds.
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
    print("  [XGBoost] Feature importances:")
    for feat, imp in importances.items():
        print(f"    {feat:<22s} {imp:.4f}")

    return model, available, col_medians


def _build_2026_rows(
    weekend_df: pd.DataFrame,
    encoders: dict,
    col_medians: pd.Series,
) -> pd.DataFrame:
    """
    Build 2026 feature rows from real race weekend data.
    Runs _prepare_features then fills NaNs with historical medians.
    """
    pred_df = _prepare_features(weekend_df, encoders)

    for col in CORE_FEATURES:
        if col in pred_df.columns and col in col_medians.index:
            pred_df[col] = pred_df[col].fillna(col_medians[col])
        elif col not in pred_df.columns:
            pred_df[col] = col_medians.get(col, 0.0)

    return pred_df


def train_and_predict(
    historical_df: pd.DataFrame,
    weekend_2026_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Train XGBoost on historical data, predict 2026 finishing positions
    from real race weekend features, return result sorted by predicted position.
    """
    encoders = _build_encoders(historical_df, weekend_2026_df)

    print("\n  --- Training XGBoost on historical Australia GP data ---")
    xgb_model, feature_cols, col_medians = _train_xgboost(historical_df, encoders)

    print("\n  --- Building 2026 prediction rows from race weekend data ---")
    pred_df = _build_2026_rows(weekend_2026_df, encoders, col_medians)
    print(f"  {len(pred_df)} drivers")

    X_2026 = pred_df[feature_cols].copy()
    for col in feature_cols:
        X_2026[col] = pd.to_numeric(X_2026[col], errors="coerce")
    X_2026 = X_2026.fillna(col_medians)

    predictions = xgb_model.predict(X_2026)

    result_df = pred_df[["Driver", "Constructor"]].copy()
    result_df["XGB_Predicted_Position"] = predictions
    result_df = result_df.sort_values("XGB_Predicted_Position").reset_index(drop=True)
    result_df["Rank"] = range(1, len(result_df) + 1)

    return result_df
