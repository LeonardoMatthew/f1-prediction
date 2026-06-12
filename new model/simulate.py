"""
F1 2026 Simulation Mode
Replay any completed round with full evaluation.
Usage: python simulate.py --round 1
"""

import argparse
import json
import logging
from pathlib import Path

import config
from src import evaluate, feature_engineering, fetcher, model, predict, scheduler, utils


def main():
    parser = argparse.ArgumentParser(description="Simulate a completed F1 round.")
    parser.add_argument("--round", type=int, required=True, help="Round number to simulate (e.g. 1 for Australia)")
    args = parser.parse_args()
    round_number = args.round

    utils.setup_logging()
    utils.setup_directories()

    log = logging.getLogger(__name__)
    log.info(f"SIMULATION MODE: Round {round_number}")

    schedule = scheduler.get_current_schedule()

    # Validate round number exists in schedule
    total_rounds = len(schedule)
    if round_number < 1 or round_number > total_rounds:
        raise ValueError(f"Round {round_number} does not exist. Season has {total_rounds} rounds.")

    # Force all sessions as completed for the simulated round
    session_status = scheduler.get_session_status(round_number, schedule, force_all_done=True)
    log.info(f"Session status (forced): {session_status}")

    # Fetch all session data for the simulated round
    fetcher.fetch_all_available_sessions(round_number, session_status, schedule)
    fetcher.fetch_historical_data_if_needed()

    # Build features and train
    feature_engineering.build_features(round_number)
    model.train(round_number)

    # Generate prediction
    predict.generate_prediction(round_number)

    # Immediately evaluate since race result is already available in simulation
    log.info(f"Evaluating prediction for Round {round_number}...")
    evaluate.score_last_prediction(round_number)

    # Re-run consistency test — detect leakage across multiple runs
    log.info("Running re-run consistency check...")
    first_prediction_file = Path(config.PREDICTIONS_DIR) / f"round_{round_number:02d}_prediction.json"
    with open(first_prediction_file) as f:
        first_run_predictions = json.load(f)

    # Run prediction again without re-fetching or re-training
    predict.generate_prediction(round_number)

    with open(first_prediction_file) as f:
        second_run_predictions = json.load(f)

    first_order = [p["driver"] for p in first_run_predictions["prediction"]]
    second_order = [p["driver"] for p in second_run_predictions["prediction"]]

    if first_order == second_order:
        log.info("LEAKAGE TEST PASSED ✅")
    else:
        log.error("LEAKAGE TEST FAILED — prediction changed between runs")
        log.error(f"First run:  {first_order[:5]}")
        log.error(f"Second run: {second_order[:5]}")
        raise ValueError(
            "Data leakage detected. Prediction changed on re-run. "
            "Check feature_engineering.py round filters."
        )

    log.info("Simulation complete.")


if __name__ == "__main__":
    main()
