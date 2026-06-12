"""
F1 2026 Race Predictor — Post-race evaluation.
Compare predictions to actual results, log accuracy.
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import config
from src.fetcher import fetch_session, fetch_race_result


def print_comparison_table(
    predicted_order: List[Dict[str, Any]],
    actual_order: List[Dict[str, Any]],
) -> None:
    """
    Print side-by-side: POS | PREDICTED | ACTUAL | DIFF
    For each position: predicted driver vs actual driver at that position.
    DIFF = actual_position - predicted_rank for the predicted driver.
    ✅ within 2 positions, ⚠ within 5, ❌ more than 5 off
    """
    pred_by_rank = {p["rank"]: p for p in predicted_order}
    actual_by_driver = {a.get("driver_id", a.get("driver", "")): a for a in actual_order}
    actual_by_pos = {int(a.get("position", a.get("final_position", 0))): a for a in actual_order}

    print("\n" + "=" * 60)
    print("  PREDICTED vs ACTUAL COMPARISON")
    print("=" * 60)
    print(f"  {'POS':<4} | {'PREDICTED':<20} | {'ACTUAL':<20} | {'DIFF':<6}")
    print("-" * 60)

    for pos in range(1, max(len(predicted_order), len(actual_order)) + 1):
        pred = pred_by_rank.get(pos, {})
        actual_at_pos = actual_by_pos.get(pos, {})
        pred_driver = pred.get("driver", pred.get("driver_id", "?"))
        actual_driver = actual_at_pos.get("driver", actual_at_pos.get("driver_id", "?"))
        # Diff: for predicted driver, how far off was our prediction?
        pred_driver_id = pred.get("driver_id", "")
        actual_pos_of_pred = actual_by_driver.get(pred_driver_id, {}).get("position", actual_by_driver.get(pred_driver_id, {}).get("final_position", pos))
        try:
            diff = int(actual_pos_of_pred) - pos
        except (TypeError, ValueError):
            diff = 0
        if abs(diff) <= 2:
            symbol = "✅"
        elif abs(diff) <= 5:
            symbol = "⚠"
        else:
            symbol = "❌"
        print(f"  P{pos:<3} | {str(pred_driver):<20} | {str(actual_driver):<20} | {symbol} {diff:+d}")
    print("=" * 60)


def season_accuracy_report() -> None:
    """Load training_log.json, print round-by-round accuracy."""
    log_path = Path(config.MODELS_DIR) / "training_log.json"
    if not log_path.exists():
        logging.info("No training log found")
        return

    with open(log_path) as f:
        log_data = json.load(f)

    if not log_data:
        return

    print("\n" + "=" * 48)
    print("  SEASON ACCURACY REPORT")
    print("=" * 48)
    for entry in log_data:
        r = entry.get("round", "?")
        acc = entry.get("podium_accuracy", entry.get("top3_accuracy", "N/A"))
        mpe = entry.get("mean_position_error", "N/A")
        print(f"  Round {r}: Podium accuracy={acc}, MAE={mpe}")
    print("=" * 48)


def score_last_prediction(round_number: int) -> Optional[Dict[str, Any]]:
    """
    After race finishes: load prediction, fetch actual result,
    compute metrics, append to training_log, print comparison.
    """
    pred_path = Path(config.PREDICTIONS_DIR) / f"round_{round_number:02d}_prediction.json"
    if not pred_path.exists():
        logging.warning("No prediction found for round %d", round_number)
        return None

    with open(pred_path) as f:
        pred_data = json.load(f)

    # Fetch actual race result
    session = fetch_session(config.CURRENT_SEASON, round_number, "R")
    if session is None:
        logging.warning("Could not fetch race result for round %d", round_number)
        return None

    actual_df = fetch_race_result(session)
    if actual_df.empty:
        logging.warning("No race results for round %d", round_number)
        return None

    # Build actual order (by position)
    actual_list = []
    for _, row in actual_df.iterrows():
        actual_list.append({
            "driver_id": str(row.get("driver_id", row.get("Driver", ""))),
            "driver": str(row.get("Driver", row.get("driver_id", ""))),
            "position": int(row.get("final_position", row.get("Position", 0))),
            "final_position": int(row.get("final_position", row.get("Position", 0))),
        })

    pred_list = pred_data.get("prediction", [])
    if not pred_list:
        return None

    # Map predicted rank to driver
    pred_by_driver = {p["driver_id"]: p for p in pred_list}
    actual_by_driver = {a["driver_id"]: a for a in actual_list}

    # Metrics
    winner_correct = False
    if pred_list and actual_list:
        pred_winner = pred_list[0].get("driver_id", "")
        actual_winner = min(actual_list, key=lambda x: x["position"])
        winner_correct = pred_winner == actual_winner.get("driver_id", "")

    pred_top3 = {p["driver_id"] for p in pred_list[:3]}
    actual_top3 = {a["driver_id"] for a in actual_list if a["position"] <= 3}
    podium_accuracy = len(pred_top3 & actual_top3) / 3 if actual_top3 else 0

    pred_top5 = {p["driver_id"] for p in pred_list[:5]}
    actual_top5 = {a["driver_id"] for a in actual_list if a["position"] <= 5}
    top5_accuracy = len(pred_top5 & actual_top5) / 5 if actual_top5 else 0

    pred_top10 = {p["driver_id"] for p in pred_list[:10]}
    actual_top10 = {a["driver_id"] for a in actual_list if a["position"] <= 10}
    top10_accuracy = len(pred_top10 & actual_top10) / 10 if actual_top10 else 0

    # Mean position error
    errors = []
    for p in pred_list:
        did = p["driver_id"]
        if did in actual_by_driver:
            pred_pos = p["rank"]
            actual_pos = actual_by_driver[did]["position"]
            errors.append(abs(pred_pos - actual_pos))
    mean_position_error = sum(errors) / len(errors) if errors else 0

    # Within 3 positions
    within_3 = sum(1 for e in errors if e <= 3) / len(errors) if errors else 0

    metrics = {
        "round": round_number,
        "winner_correct": winner_correct,
        "podium_accuracy": round(podium_accuracy, 4),
        "top5_accuracy": round(top5_accuracy, 4),
        "top10_accuracy": round(top10_accuracy, 4),
        "mean_position_error": round(mean_position_error, 4),
        "positions_within_3": round(within_3, 4),
    }

    # Append to training log
    log_path = Path(config.MODELS_DIR) / "training_log.json"
    log_data = []
    if log_path.exists():
        with open(log_path) as f:
            log_data = json.load(f)

    # Update last entry or add new
    updated = False
    for i in range(len(log_data) - 1, -1, -1):
        if log_data[i].get("round") == round_number:
            log_data[i].update(metrics)
            updated = True
            break
    if not updated:
        log_data.append(metrics)

    with open(log_path, "w") as f:
        json.dump(log_data, f, indent=2)

    logging.info("Evaluation: winner_correct=%s, podium=%.2f%%, MAE=%.2f",
                 winner_correct, podium_accuracy * 100, mean_position_error)

    # Print comparison
    print_comparison_table(pred_list, actual_list)
    season_accuracy_report()

    return metrics
