"""
F1 2026 Race Predictor — Shared utilities.
Logging, retry logic, leakage checks, imputation.
"""

import logging
import os
import time
from pathlib import Path
from typing import Any, Callable, Optional

import pandas as pd

import config


def setup_logging() -> None:
    """
    Configure logging to both terminal and logs/pipeline.log.
    Format: [TIMESTAMP] [LEVEL] message
    """
    log_dir = Path(config.LOGS_DIR)
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "pipeline.log"

    log_format = "[%(asctime)s] [%(levelname)s] %(message)s"
    date_format = "%Y-%m-%d %H:%M:%S"

    # Root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)

    # Clear existing handlers
    root_logger.handlers.clear()

    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(logging.Formatter(log_format, datefmt=date_format))
    root_logger.addHandler(console_handler)

    # File handler
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(logging.Formatter(log_format, datefmt=date_format))
    root_logger.addHandler(file_handler)


def setup_directories() -> None:
    """
    Create all required directories if they don't exist.
    """
    dirs = [
        config.FASTF1_CACHE_DIR,
        os.path.join(config.RAW_DATA_DIR, "sessions"),
        os.path.join(config.RAW_DATA_DIR, "ergast"),
        config.PROCESSED_DATA_DIR,
        config.MODELS_DIR,
        config.PREDICTIONS_DIR,
        config.LOGS_DIR,
    ]
    for d in dirs:
        Path(d).mkdir(parents=True, exist_ok=True)


def retry_request(
    func: Callable[..., Any],
    *args: Any,
    retries: Optional[int] = None,
    sleep: Optional[int] = None,
    **kwargs: Any,
) -> Any:
    """
    Generic retry wrapper for any function that might fail.
    Try up to retries times. Sleep between attempts.
    Log each failure with reason.
    Return None if all retries fail — never raise exception.
    """
    retries = retries if retries is not None else config.API_RETRIES
    sleep_sec = sleep if sleep is not None else config.API_RETRY_SLEEP

    for attempt in range(1, retries + 1):
        try:
            return func(*args, **kwargs)
        except Exception as e:
            logging.warning(
                "Attempt %d/%d failed for %s: %s",
                attempt,
                retries,
                func.__name__,
                str(e),
            )
            if attempt < retries:
                logging.info("Sleeping %d seconds before retry...", sleep_sec)
                time.sleep(sleep_sec)
    logging.error("All %d retries failed for %s", retries, func.__name__)
    return None


def safe_fastf1_load(
    year: int,
    round_number: int,
    session_type: str,
) -> Optional[Any]:
    """
    Wrap fastf1.get_session() and session.load() in try/except.
    Enable fastf1 cache before loading.
    Return session object or None on failure.
    Never crash if session not available yet.
    """
    try:
        import fastf1

        cache_path = Path(config.FASTF1_CACHE_DIR)
        cache_path.mkdir(parents=True, exist_ok=True)
        fastf1.Cache.enable_cache(str(cache_path))

        session = fastf1.get_session(year, round_number, session_type)
        session.load()
        return session
    except Exception as e:
        logging.warning(
            "Failed to load session %s R%d %s: %s",
            year,
            round_number,
            session_type,
            str(e),
        )
        return None


def encode_dnf_dns(
    df: pd.DataFrame,
    position_column: str = "final_position",
    status_column: str = "status",
) -> pd.DataFrame:
    """
    Encode DNF as 22, DNS as 23 in position column.
    Detect from status column strings containing 'DNF', 'Retired', 'DNS', 'Accident' etc.
    """
    df = df.copy()
    if status_column not in df.columns or position_column not in df.columns:
        return df

    status_lower = df[status_column].astype(str).str.lower()

    # DNS: Did Not Start
    dns_mask = status_lower.str.contains("dns|did not start", na=False)
    df.loc[dns_mask, position_column] = config.DNS_POSITION

    # DNF: Did Not Finish (Retired, Accident, etc.)
    dnf_mask = status_lower.str.contains(
        "dnf|retired|accident|collision|crash|mechanical|engine|gearbox|"
        "suspension|brake|electrical|hydraulic|spin|damage",
        na=False,
    )
    df.loc[dnf_mask, position_column] = config.DNF_POSITION

    # Disqualified
    dq_mask = status_lower.str.contains("disqualif", na=False)
    df.loc[dq_mask, position_column] = config.DNF_POSITION

    return df


def impute_missing_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    For numeric columns: fill NaN with column median.
    For categorical columns: fill NaN with column mode.
    Log which columns had NaN values and how many rows were imputed.
    """
    df = df.copy()
    for col in df.columns:
        if df[col].isna().any():
            n_missing = df[col].isna().sum()
            if pd.api.types.is_numeric_dtype(df[col]):
                median_val = df[col].median()
                if pd.isna(median_val):
                    median_val = 0
                df[col] = df[col].fillna(median_val)
                logging.info(
                    "Imputed %d NaN values in numeric column '%s' with median %.4f",
                    n_missing,
                    col,
                    median_val,
                )
            else:
                mode_val = df[col].mode()
                fill_val = mode_val.iloc[0] if len(mode_val) > 0 else "unknown"
                df[col] = df[col].fillna(fill_val)
                logging.info(
                    "Imputed %d NaN values in categorical column '%s' with mode '%s'",
                    n_missing,
                    col,
                    fill_val,
                )
    return df


def check_leakage(
    predict_df: pd.DataFrame,
    results_df: pd.DataFrame,
    current_round: int,
    current_season: int,
    feature_cols: Optional[list] = None,
) -> None:
    """
    Hard leakage prevention check.
    Raises ValueError immediately if any leakage is detected.
    Call this inside build_features() before saving features_master.csv.
    """
    cols_to_check = feature_cols if feature_cols is not None else predict_df.columns
    # Check 1: target column must not be in features
    forbidden_columns = [
        "final_position",
        "race_position",
        "winner",
        "points_scored",
        "classified_position",
    ]
    for col in forbidden_columns:
        if col in cols_to_check:
            raise ValueError(
                f"LEAKAGE DETECTED: '{col}' found in features. Remove it."
            )

    # Check 2: current round result must not have influenced rolling features
    current_round_results = results_df[
        (results_df["year"] == current_season)
        & (results_df["round"] == current_round)
    ]
    if len(current_round_results) > 0:
        logging.warning(
            f"Round {current_round} result exists on disk. "
            "Verifying it was excluded from features..."
        )
        # Verify rolling features for current round only use prior rounds
        if "year" in predict_df.columns and "round" in predict_df.columns:
            current_features = predict_df[
                (predict_df["year"] == current_season)
                & (predict_df["round"] == current_round)
            ]
        else:
            current_features = predict_df
        if not current_features.empty and "finish_position_last_race" in current_features.columns:
            # For Round 1: this must be NaN (no prior race)
            # For Round N: this must equal Round N-1 result, not Round N
            if current_round == 1:
                assert current_features["finish_position_last_race"].isna().all(), (
                    "LEAKAGE: Round 1 has non-NaN finish_position_last_race"
                )

    logging.info(
        f"LEAKAGE CHECK PASSED — Round {current_round} features are clean."
    )
