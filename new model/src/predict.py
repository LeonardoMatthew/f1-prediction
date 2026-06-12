"""
F1 2026 Race Predictor — Prediction output.
Load model, generate prediction, save JSON, print table.
"""

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import pandas as pd

import config
from src.scheduler import get_circuit_info, get_current_schedule


def _save_prediction_md(output: Dict[str, Any], md_path: Path, completed_2026: int) -> None:
    """Save prediction as a readable markdown file."""
    circuit = output.get("circuit", "Unknown")
    round_num = output.get("round", 0)
    predicted_at = output.get("predicted_at", "")
    sessions = output.get("sessions_used", [])
    model_type = output.get("model_type", "Unknown")
    pred_list = output.get("prediction", [])

    lines = [
        f"# F1 2026 Round {round_num} — {circuit} Prediction",
        "",
        f"**Predicted at:** {predicted_at}",
        f"**Sessions used:** {', '.join(sessions) or 'None'}",
        f"**Model:** {model_type} | **2026 races trained on:** {completed_2026}",
        "",
        "## Predicted Finishing Order",
        "",
        "| Pos | Driver | Team | Predicted Position |",
        "|-----|--------|------|---------------------|",
    ]
    for p in pred_list:
        lines.append(f"| P{p['rank']} | {p['driver']} | {p['team']} | {p['predicted_position']} |")

    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def print_accuracy_warning(completed_2026_races: int) -> None:
    """Print calibrated warning based on 2026 data availability."""
    if completed_2026_races <= 2:
        msg = "LOW CONFIDENCE — minimal 2026 data"
    elif completed_2026_races <= 6:
        msg = "MEDIUM CONFIDENCE — model improving"
    elif completed_2026_races <= 12:
        msg = "GOOD CONFIDENCE — solid 2026 dataset"
    else:
        msg = "HIGH CONFIDENCE — mature 2026 model"
    print(f"\n{'='*48}")
    print(f"  {msg}")
    print(f"{'='*48}")


def _check_feature_differentiation(predict_df: pd.DataFrame, feature_cols: list) -> None:
    """Check if features differentiate drivers. Log warning if >50% constant or NaN."""
    if not feature_cols:
        return
    X = predict_df[feature_cols]
    constant_or_nan = 0
    for col in feature_cols:
        if col not in X.columns:
            constant_or_nan += 1
            continue
        s = X[col]
        if s.isna().all() or s.nunique() <= 1:
            constant_or_nan += 1
    pct = constant_or_nan / len(feature_cols)
    if pct > 0.5:
        logging.warning(
            "WARNING: Features may not be differentiating drivers. %d of %d features are constant or NaN.",
            constant_or_nan,
            len(feature_cols),
        )


def _cold_start_predict(predict_df: pd.DataFrame) -> pd.Series:
    """Cold start formula when no 2026 races exist. Lower = better."""
    gp = predict_df["grid_position"].fillna(11).astype(float)
    fp2 = predict_df.get("fp2_long_run_rank", pd.Series(0, index=predict_df.index)).fillna(11)
    fp_avg = predict_df.get("fp_avg_pace_rank", pd.Series(0, index=predict_df.index)).fillna(11)
    return gp * 0.60 + fp2 * 0.25 + fp_avg * 0.15


def generate_prediction(current_round: int) -> Optional[Dict[str, Any]]:
    """
    Load model, load current_round features, predict, rank.
    Use cold start formula when completed_2026_races == 0.
    Save to predictions/round_XX_prediction.json.
    Print formatted table to terminal.
    """
    features_path = Path(config.PROCESSED_DATA_DIR) / "features_master.csv"
    model_path = Path(config.MODELS_DIR) / "best_model.pkl"
    scaler_path = Path(config.MODELS_DIR) / "scaler.pkl"
    log_path = Path(config.MODELS_DIR) / "training_log.json"

    if not features_path.exists():
        logging.warning("Features not found. Run feature_engineering first.")
        return None

    df = pd.read_csv(features_path)
    predict_df = df[(df["year"] == config.CURRENT_SEASON) & (df["round"] == current_round)]
    if predict_df.empty:
        logging.warning("No features for current round %d", current_round)
        return None

    # Read completed_2026 early to decide cold start vs model
    completed_2026 = 0
    model_type = "Unknown"
    if log_path.exists():
        with open(log_path) as f:
            log_data = json.load(f)
        if log_data:
            completed_2026 = log_data[-1].get("completed_2026_races", 0)
            model_type = log_data[-1].get("model_type", "Unknown")

    exclude_cols = ["year", "round", "driver_id", "constructor_id", "circuit_id", config.TARGET_COLUMN]
    # Load saved feature list when using model (from feature selection or training)
    feature_names_path = Path(config.MODELS_DIR) / "feature_names.json"
    selected_path = Path(config.MODELS_DIR) / "selected_features.json"
    if completed_2026 > 0 and (feature_names_path.exists() or selected_path.exists()):
        fp = feature_names_path if feature_names_path.exists() else selected_path
        with open(fp) as f:
            feature_cols = json.load(f)
        # Keep full list; reindex will add missing columns as NaN, fillna(0) handles them
    else:
        feature_cols = [c for c in predict_df.columns if c not in exclude_cols and pd.api.types.is_numeric_dtype(predict_df[c])]
    if not feature_cols:
        feature_cols = [c for c in predict_df.columns if c not in exclude_cols]

    # Feature debug: constant/NaN check
    _check_feature_differentiation(predict_df, feature_cols)

    predict_df = predict_df.copy()

    if completed_2026 == 0:
        # Cold start: no 2026 race data, use weighted formula
        model_type = "ColdStart"
        predict_df["predicted_position"] = _cold_start_predict(predict_df)
    else:
        # Use trained model
        if not model_path.exists() or not scaler_path.exists():
            logging.warning("Model or scaler not found. Run training first.")
            return None
        # Use reindex to match model's expected column order; fill missing with 0
        X = predict_df.reindex(columns=feature_cols).fillna(0)
        model = joblib.load(model_path)
        scaler = joblib.load(scaler_path)
        X_scaled = scaler.transform(X)
        predict_df["predicted_position"] = model.predict(X_scaled)
        # Feature importance (when available)
        if hasattr(model, "feature_importances_"):
            imp = pd.Series(model.feature_importances_, index=feature_cols).sort_values(ascending=False)
            logging.info("Feature importance (top 20):\n%s", imp.head(20).to_string())
        elif hasattr(model, "m1") and hasattr(model.m1, "feature_importances_"):
            imp = pd.Series(model.m1.feature_importances_, index=feature_cols).sort_values(ascending=False)
            logging.info("Feature importance (top 20):\n%s", imp.head(20).to_string())

    # Always rank within the race: 1 through 22
    predict_df["rank"] = predict_df["predicted_position"].rank(method="first").astype(int)
    predict_df = predict_df.sort_values("rank").reset_index(drop=True)

    # Driver and team names
    schedule = get_current_schedule()
    circuit_info = get_circuit_info(current_round, schedule)
    circuit_name = circuit_info.get("circuit_name", "Unknown")

    try:
        from src.fetcher import fetch_driver_info, fetch_constructor_info
        drivers = fetch_driver_info(config.CURRENT_SEASON)
        constructors = fetch_constructor_info(config.CURRENT_SEASON)
        driver_map = drivers.set_index("driver_id")["full_name"].to_dict() if not drivers.empty else {}
        team_map = constructors.set_index("constructor_id")["name"].to_dict() if not constructors.empty else {}
    except Exception:
        driver_map = {}
        team_map = {}

    prediction_list = []
    for _, row in predict_df.iterrows():
        driver_id = str(row["driver_id"])
        driver_name = driver_map.get(driver_id, driver_id)
        team_name = team_map.get(str(row.get("constructor_id", "")), str(row.get("constructor_id", "")))
        prediction_list.append({
            "rank": int(row["rank"]),
            "driver": driver_name,
            "team": team_name,
            "driver_id": driver_id,
            "predicted_position": int(row["rank"]),  # Show ranked order 1-22, not raw value
        })

    # Sessions used
    sessions_used = []
    for stype in ["FP1", "FP2", "FP3", "Q", "SQ", "S"]:
        p = Path(config.RAW_DATA_DIR) / "sessions" / f"{config.CURRENT_SEASON}_R{current_round}_{stype}_results.csv"
        if not p.exists():
            p = Path(config.RAW_DATA_DIR) / "sessions" / f"{config.CURRENT_SEASON}_R{current_round}_{stype}_laps.csv"
        if p.exists():
            sessions_used.append(stype)

    output = {
        "round": current_round,
        "circuit": circuit_name,
        "predicted_at": datetime.now().isoformat(),
        "sessions_used": sessions_used,
        "model_type": model_type,
        "prediction": prediction_list,
    }

    Path(config.PREDICTIONS_DIR).mkdir(parents=True, exist_ok=True)
    out_path = Path(config.PREDICTIONS_DIR) / f"round_{current_round:02d}_prediction.json"
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)

    # Also save as readable markdown
    md_path = Path(config.PREDICTIONS_DIR) / f"round_{current_round:02d}_prediction.md"
    _save_prediction_md(output, md_path, completed_2026)
    logging.info("Saved prediction to %s and %s", out_path, md_path)

    # Print table
    print("\n" + "=" * 48)
    print(f"  F1 2026 ROUND {current_round} — {circuit_name.upper()} PREDICTION")
    print(f"  Sessions used: {', '.join(sessions_used) or 'None'}")
    print(f"  Model: {model_type} | 2026 races trained on: {completed_2026}")
    print("=" * 48)
    print(f"  {'POS':<4} | {'Driver':<20} | {'Team':<15}")
    print("-" * 48)
    for p in prediction_list:
        print(f"  P{p['rank']:<3} | {p['driver']:<20} | {p['team']:<15}")
    print("=" * 48)
    print_accuracy_warning(completed_2026)
    print("=" * 48)

    return output
