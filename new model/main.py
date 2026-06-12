"""
F1 2026 Fully Automated Race Predictor
Run: python main.py
No manual input. No hardcoded results. No simulation logic.
"""

import logging
import config
from src import evaluate, feature_engineering, fetcher, model, predict, scheduler, utils


def log(msg: str) -> None:
    logging.info(msg)


def main() -> None:
    utils.setup_logging()
    utils.setup_directories()

    # Guard: prevent accidental simulation config being left in config.py
    if hasattr(config, "SIMULATE_PREDICT_ROUND"):
        raise ValueError(
            "SIMULATE_PREDICT_ROUND found in config.py. "
            "Remove it from config.py and use: python simulate.py --round N instead."
        )

    schedule = scheduler.get_current_schedule()
    current_round = scheduler.detect_current_round(schedule)
    session_status = scheduler.get_session_status(current_round, schedule)

    log(f"Current round: {current_round}")
    log(f"Session status: {session_status}")

    fetcher.fetch_all_available_sessions(current_round, session_status, schedule)
    fetcher.fetch_historical_data_if_needed()
    feature_engineering.build_features(current_round)
    model.train(current_round)

    if session_status.get("qualifying_done"):
        predict.generate_prediction(current_round)

    if session_status.get("previous_race_done"):
        evaluate.score_last_prediction(current_round - 1)

    log("Pipeline complete.")


if __name__ == "__main__":
    main()
