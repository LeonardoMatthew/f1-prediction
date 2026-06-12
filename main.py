"""
F1 2026 Melbourne GP Prediction Model — XGBoost + Monte Carlo
Main entrypoint: initializes cache, trains XGBoost, runs simulation.

Usage:
    python main.py
    python main.py --cache-dir ./my_cache
"""

import argparse
import os

import fastf1


def setup_cache(cache_dir: str = "./cache") -> None:
    os.makedirs(cache_dir, exist_ok=True)
    fastf1.Cache.enable_cache(cache_dir)
    print(f"[OK] fastf1 cache enabled at: {os.path.abspath(cache_dir)}")


def main():
    parser = argparse.ArgumentParser(description="F1 2026 Melbourne GP Prediction")
    parser.add_argument(
        "--cache-dir",
        default=os.environ.get("FASTF1_CACHE", "./cache"),
        help="fastf1 cache directory (default: ./cache or $FASTF1_CACHE)",
    )
    args = parser.parse_args()

    setup_cache(args.cache_dir)

    from data_loader import load_australia_gp_data, load_2026_weekend_data
    from model import train_model
    from predict import predict_and_visualize

    print("\n" + "=" * 70)
    print("  F1 2026 MELBOURNE GP PREDICTION — XGBoost + Monte Carlo")
    print("  (Race Weekend Data — Overcoming the Black Swan)")
    print("=" * 70)

    print("\n=== Phase 1: Loading historical Australia GP data (2022-2025) ===")
    historical_df = load_australia_gp_data(
        years=[2022, 2023, 2024, 2025],
        fallback_dir="local_data",
    )
    print(f"Historical data: {len(historical_df)} rows")

    print("\n=== Phase 2: Loading 2026 Melbourne weekend data (FP + Qualifying) ===")
    weekend_2026_df = load_2026_weekend_data(
        event="Australia",
        fallback="melbourne_2026_weekend.json",
    )
    print(f"2026 weekend data: {len(weekend_2026_df)} drivers")

    print("\n=== Phase 3: Training XGBoost on historical data ===")
    artifacts = train_model(historical_df, weekend_2026_df=weekend_2026_df)

    print("\n=== Phase 4: Predicting Melbourne 2026 with Monte Carlo ===")
    predict_and_visualize(artifacts)

    print("\n" + "=" * 70)
    print("  PREDICTION COMPLETE")
    print("  Outputs: melbourne_2026_predictions.csv")
    print("           melbourne_2026_win_probability.png")
    print("           melbourne_2026_position_distribution.png")
    print("=" * 70)


if __name__ == "__main__":
    main()
