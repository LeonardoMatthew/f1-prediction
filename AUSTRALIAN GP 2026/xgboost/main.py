"""
F1 2026 Australian GP — XGBoost-Only Top 3 Predictor

Uses real race weekend data (FP1/FP2/FP3 + Qualifying) to predict
the top 3 finishers with a single XGBoost model. No Monte Carlo.

Usage:
    python main.py
"""

import os
import sys
from pathlib import Path

LOCAL_DIR = str(Path(__file__).resolve().parent)
PROJECT_ROOT = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, LOCAL_DIR)

import fastf1

CACHE_DIR = os.path.join(PROJECT_ROOT, "cache")


def main():
    os.makedirs(CACHE_DIR, exist_ok=True)
    fastf1.Cache.enable_cache(CACHE_DIR)
    print(f"[OK] fastf1 cache: {CACHE_DIR}")

    from data_loader import load_australia_gp_data, load_2026_weekend_data
    from model import train_and_predict

    print("\n" + "=" * 60)
    print("  F1 2026 AUSTRALIAN GP — XGBoost-Only Predictor")
    print("=" * 60)

    print("\n=== Loading historical Australia GP data (2022-2025) ===")
    historical_df = load_australia_gp_data(
        years=[2022, 2023, 2024, 2025],
        fallback_dir=os.path.join(PROJECT_ROOT, "local_data"),
    )
    print(f"  Historical data: {len(historical_df)} rows")

    print("\n=== Loading 2026 Melbourne weekend data (FP + Qualifying) ===")
    weekend_2026_df = load_2026_weekend_data(
        event="Australia",
        fallback=os.path.join(PROJECT_ROOT, "melbourne_2026_weekend.json"),
    )
    print(f"  2026 weekend data: {len(weekend_2026_df)} drivers")

    print("\n=== Training and predicting ===")
    result_df = train_and_predict(historical_df, weekend_2026_df)

    top3 = result_df.head(3)

    print("\n  " + "=" * 58)
    print("  2026 Australian GP — XGBoost Prediction (Top 3)")
    print("  " + "=" * 58)
    print(f"  {'Rank':<6s} {'Driver':<10s} {'Team':<22s} {'XGB Pred':>10s}")
    print("  " + "-" * 58)
    for _, row in top3.iterrows():
        print(f"  P{row['Rank']:<4d} {row['Driver']:<10s} "
              f"{row['Constructor']:<22s} {row['XGB_Predicted_Position']:>9.2f}")
    print("  " + "=" * 58)

    output_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(output_dir, "top3_predictions.csv")
    top3[["Rank", "Driver", "Constructor", "XGB_Predicted_Position"]].to_csv(
        csv_path, index=False,
    )
    print(f"\n  Saved to {csv_path}")


if __name__ == "__main__":
    main()
