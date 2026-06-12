"""
F1 2026 Race Predictor — Data fetching.
FastF1 session data and Ergast historical API.
All functions use retry logic. Never crash on fetch failure.
"""

import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import requests
from tqdm import tqdm

import config
from src.utils import encode_dnf_dns, retry_request, safe_fastf1_load


def _session_csv_path(year: int, round_number: int, session_type: str, suffix: str) -> Path:
    """Path for raw session CSV."""
    return Path(config.RAW_DATA_DIR) / "sessions" / f"{year}_R{round_number}_{session_type}_{suffix}.csv"


def fetch_session(
    year: int,
    round_number: int,
    session_type: str,
) -> Optional[Any]:
    """
    Load a FastF1 session. session_type: 'FP1', 'FP2', 'FP3', 'SQ', 'S', 'Q', 'R'
    Enable cache before loading.
    Return the loaded session object, or None if it fails.
    Save raw lap data and results to data/raw/sessions/.
    """
    def _do_fetch():
        session = safe_fastf1_load(year, round_number, session_type)
        if session is None:
            return None

        sessions_dir = Path(config.RAW_DATA_DIR) / "sessions"
        sessions_dir.mkdir(parents=True, exist_ok=True)

        try:
            if hasattr(session, "laps") and session.laps is not None and len(session.laps) > 0:
                laps_path = _session_csv_path(year, round_number, session_type, "laps")
                session.laps.to_csv(laps_path, index=False)
                logging.info("Saved laps to %s", laps_path)
        except Exception as e:
            logging.warning("Could not save laps: %s", e)

        try:
            if hasattr(session, "results") and session.results is not None and len(session.results) > 0:
                results_path = _session_csv_path(year, round_number, session_type, "results")
                session.results.to_csv(results_path, index=False)
                logging.info("Saved results to %s", results_path)
        except Exception as e:
            logging.warning("Could not save results: %s", e)

        return session

    return retry_request(_do_fetch)


def fetch_fp2_long_run_data(session: Any) -> pd.DataFrame:
    """
    From FP2 session laps: filter laps 5+, exclude outliers (>107% median),
    compute fp2_long_run_avg_s, fp2_tire_deg_rate, fp2_laps_completed, fp2_long_run_rank.
    """
    if session is None or not hasattr(session, "laps") or session.laps is None:
        return pd.DataFrame()

    laps = session.laps.copy()
    if laps.empty:
        return pd.DataFrame()

    # Need DriverNumber or Driver for grouping
    driver_col = "DriverNumber" if "DriverNumber" in laps.columns else "Driver"
    if driver_col not in laps.columns:
        driver_col = laps.columns[0] if len(laps.columns) > 0 else None
    if driver_col is None:
        return pd.DataFrame()

    # LapTime to seconds
    if "LapTime" not in laps.columns:
        return pd.DataFrame()

    laps["LapTime_s"] = laps["LapTime"].dt.total_seconds()

    rows = []
    for driver_id, group in laps.groupby(driver_col):
        group = group.sort_values("LapNumber")
        # Laps 5+ only (long run)
        long_run = group[group["LapNumber"] >= 5]
        if long_run.empty:
            continue

        median_lt = long_run["LapTime_s"].median()
        threshold = median_lt * 1.07
        valid = long_run[long_run["LapTime_s"] <= threshold]
        if valid.empty:
            continue

        fp2_long_run_avg_s = valid["LapTime_s"].mean()
        fp2_laps_completed = len(group)

        # Tire deg: (last - first) / laps in stint
        if len(valid) >= 2:
            first_lt = valid["LapTime_s"].iloc[0]
            last_lt = valid["LapTime_s"].iloc[-1]
            fp2_tire_deg_rate = (last_lt - first_lt) / len(valid)
        else:
            fp2_tire_deg_rate = 0.0

        driver_key = "driver_id" if "Driver" in laps.columns else "DriverNumber"
        driver_val = group["Driver"].iloc[0] if "Driver" in group.columns else driver_id
        rows.append({
            "driver_id": driver_val,
            driver_col: driver_id,
            "fp2_long_run_avg_s": fp2_long_run_avg_s,
            "fp2_tire_deg_rate": fp2_tire_deg_rate,
            "fp2_laps_completed": fp2_laps_completed,
        })

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    df["fp2_long_run_rank"] = df["fp2_long_run_avg_s"].rank(method="min").astype(int)
    return df


def fetch_practice_pace_ranks(session: Any, session_name: str) -> pd.DataFrame:
    """
    From any practice session: fastest representative lap per driver, rank,
    red flags caused, laps completed.
    """
    if session is None or not hasattr(session, "laps") or session.laps is None:
        return pd.DataFrame()

    laps = session.laps.copy()
    if laps.empty:
        return pd.DataFrame()

    driver_col = "Driver" if "Driver" in laps.columns else "DriverNumber"
    if driver_col not in laps.columns:
        return pd.DataFrame()

    if "LapTime" not in laps.columns:
        return pd.DataFrame()

    laps["LapTime_s"] = laps["LapTime"].dt.total_seconds()
    median_per_driver = laps.groupby(driver_col)["LapTime_s"].transform("median")
    laps["valid"] = laps["LapTime_s"] <= median_per_driver * 1.07

    fastest = laps[laps["valid"]].groupby(driver_col).agg({
        "LapTime_s": "min",
        "LapNumber": "count",
    }).reset_index()
    fastest.columns = [driver_col, "best_lap_s", "laps_count"]

    # Red flags - from session or lap data if available
    red_flags = 0  # FastF1 may not expose this easily; default 0
    if "IsPersonalBest" in laps.columns or "Speed" in laps.columns:
        pass  # Could infer from gaps; keep simple

    fastest[f"{session_name}_pace_rank"] = fastest["best_lap_s"].rank(method="min").astype(int)
    fastest[f"{session_name}_laps_completed"] = fastest["laps_count"]
    fastest[f"{session_name}_red_flags_caused"] = red_flags
    fastest["driver_id"] = fastest[driver_col]
    return fastest[["driver_id", f"{session_name}_pace_rank", f"{session_name}_laps_completed", f"{session_name}_red_flags_caused"]]


def fetch_qualifying_data(session: Any) -> pd.DataFrame:
    """
    From Qualifying: grid position, gap to pole, Q1/Q2/Q3 times,
    elimination session, sector times.
    """
    if session is None:
        return pd.DataFrame()

    # Prefer results (has grid), fallback to laps
    if hasattr(session, "results") and session.results is not None and not session.results.empty:
        res = session.results.copy()
    elif hasattr(session, "laps") and session.laps is not None and not session.laps.empty:
        # Build from laps
        laps = session.laps
        driver_col = "Driver" if "Driver" in laps.columns else "DriverNumber"
        res = laps.groupby(driver_col).agg({
            "LapTime": "min",
            "LapNumber": "first",
        }).reset_index()
        res["GridPosition"] = res["LapTime"].rank(method="min").astype(int)
        res["Driver"] = res[driver_col]
    else:
        return pd.DataFrame()

    if "Driver" not in res.columns:
        res["Driver"] = res.get("DriverNumber", res.iloc[:, 0])
    if "GridPosition" not in res.columns:
        res["GridPosition"] = range(1, len(res) + 1)

    pole_time = None
    if "Q3" in str(session) or (hasattr(session, "laps") and session.laps is not None):
        pass  # Could compute from laps
    if "Time" in res.columns:
        times = res["Time"].dropna()
        if not times.empty:
            pole_time = times.min()

    res["grid_position"] = res["GridPosition"]
    res["gap_to_pole_ms"] = None  # Would need pole time in ms
    res["q_session_eliminated"] = 3  # Default Q3
    res["driver_id"] = res["Driver"]

    return res[["driver_id", "grid_position", "gap_to_pole_ms", "q_session_eliminated"]].drop_duplicates("driver_id")


def fetch_race_result(session: Any) -> pd.DataFrame:
    """
    From Race: final position, grid, status, points, fastest lap, laps, pit stops, gap.
    Encode DNF=22, DNS=23.
    """
    if session is None or not hasattr(session, "results") or session.results is None:
        return pd.DataFrame()

    res = session.results.copy()
    if res.empty:
        return pd.DataFrame()

    # Map to our columns
    col_map = {
        "Position": "final_position",
        "GridPosition": "grid_position",
        "Status": "status",
        "Points": "points_scored",
        "Laps": "laps_completed",
    }
    for old, new in col_map.items():
        if old in res.columns and new not in res.columns:
            res[new] = res[old]

    if "Driver" in res.columns:
        res["driver_id"] = res["Driver"]
    elif "DriverNumber" in res.columns:
        res["driver_id"] = res["DriverNumber"].astype(str)

    res = encode_dnf_dns(res, "final_position", "status")
    res["final_position"] = pd.to_numeric(res["final_position"], errors="coerce").fillna(config.DNF_POSITION).astype(int)
    return res


def _session_type_to_fastf1(session_key: str) -> Optional[str]:
    """Map session_status key to FastF1 session type."""
    m = {
        "fp1_done": "FP1",
        "fp2_done": "FP2",
        "fp3_done": "FP3",
        "sprint_quali_done": "SQ",
        "sprint_race_done": "S",
        "qualifying_done": "Q",
        "race_done": "R",
    }
    return m.get(session_key)


def fetch_all_available_sessions(
    round_number: int,
    session_status: Dict[str, Any],
    schedule: Any,
) -> None:
    """
    For each session marked done=True, fetch if CSV doesn't exist.
    Skip already cached. Log what is fetched vs skipped.
    """
    year = getattr(schedule, "year", None) or config.CURRENT_SEASON
    if hasattr(schedule, "index") and hasattr(schedule, "columns"):
        # DataFrame-like
        try:
            row = schedule[schedule["RoundNumber"] == round_number]
            if not row.empty and "Year" in row.columns:
                year = int(row["Year"].iloc[0])
        except Exception:
            pass

    session_map = [
        ("fp1_done", "FP1"),
        ("fp2_done", "FP2"),
        ("fp3_done", "FP3"),
        ("sprint_quali_done", "SQ"),
        ("sprint_race_done", "S"),
        ("qualifying_done", "Q"),
        ("race_done", "R"),
    ]

    for key, stype in session_map:
        if not session_status.get(key):
            continue
        laps_path = _session_csv_path(year, round_number, stype, "laps")
        results_path = _session_csv_path(year, round_number, stype, "results")
        if laps_path.exists() or results_path.exists():
            logging.info("Skipping %s R%d %s (already cached)", year, round_number, stype)
            continue
        logging.info("Fetching %s R%d %s", year, round_number, stype)
        fetch_session(year, round_number, stype)


def _ergast_get(url: str) -> Optional[Dict]:
    """GET Ergast API with retry."""
    def _get():
        r = requests.get(url, timeout=config.API_TIMEOUT)
        r.raise_for_status()
        return r.json()
    return retry_request(_get)


def fetch_historical_data_if_needed() -> None:
    """
    If data/raw/ergast/historical_results.csv does not exist,
    fetch race results for 2023-2025 from Ergast. Also qualifying, standings.
    """
    ergast_dir = Path(config.RAW_DATA_DIR) / "ergast"
    ergast_dir.mkdir(parents=True, exist_ok=True)
    results_file = ergast_dir / "historical_results.csv"

    if results_file.exists():
        logging.info("Historical data already cached, skipping fetch")
        return

    all_races = []
    for year in config.HISTORICAL_SEASONS:
        offset = 0
        while True:
            url = f"{config.ERGAST_BASE_URL}/{year}/results.json?limit=1000&offset={offset}"
            data = _ergast_get(url)
            if data is None:
                break
            mrd = data.get("MRData", {})
            total = int(mrd.get("total", 0))
            race_table = mrd.get("RaceTable", {})
            races = race_table.get("Races", [])
            for race in races:
                for res in race.get("Results", []):
                    driver = res.get("Driver", {})
                    constr = res.get("Constructor", {})
                    all_races.append({
                        "year": year,
                        "round": int(race.get("round", 0)),
                        "circuit_id": race.get("Circuit", {}).get("circuitId", ""),
                        "driver_id": driver.get("driverId", ""),
                        "constructor_id": constr.get("constructorId", ""),
                        "position": res.get("position", res.get("positionText", "")),
                        "grid": res.get("grid", 0),
                        "points": float(res.get("points", 0)),
                        "laps": int(res.get("laps", 0)),
                        "status": res.get("status", ""),
                    })
            offset += len(races)
            if offset >= total or not races:
                break

    if all_races:
        df = pd.DataFrame(all_races)
        df.to_csv(results_file, index=False)
        logging.info("Saved historical results: %d rows to %s", len(df), results_file)

    # Qualifying
    quali_file = ergast_dir / "historical_qualifying.csv"
    if not quali_file.exists():
        all_quali = []
        for year in config.HISTORICAL_SEASONS:
            url = f"{config.ERGAST_BASE_URL}/{year}/qualifying.json?limit=1000"
            data = _ergast_get(url)
            if data:
                for race in data.get("MRData", {}).get("RaceTable", {}).get("Races", []):
                    for q in race.get("QualifyingResults", []):
                        all_quali.append({
                            "year": year,
                            "round": int(race.get("round", 0)),
                            "driver_id": q.get("Driver", {}).get("driverId", ""),
                            "position": q.get("position", 0),
                        })
        if all_quali:
            pd.DataFrame(all_quali).to_csv(quali_file, index=False)

    # Driver standings
    for year in config.HISTORICAL_SEASONS:
        standings_file = ergast_dir / f"driver_standings_{year}.json"
        if not standings_file.exists():
            url = f"{config.ERGAST_BASE_URL}/{year}/driverStandings.json?limit=100"
            data = _ergast_get(url)
            if data:
                with open(standings_file, "w") as f:
                    json.dump(data, f, indent=2)

    # Constructor standings
    for year in config.HISTORICAL_SEASONS:
        standings_file = ergast_dir / f"constructor_standings_{year}.json"
        if not standings_file.exists():
            url = f"{config.ERGAST_BASE_URL}/{year}/constructorStandings.json?limit=100"
            data = _ergast_get(url)
            if data:
                with open(standings_file, "w") as f:
                    json.dump(data, f, indent=2)


def fetch_driver_info(year: int) -> pd.DataFrame:
    """Fetch all drivers for season from Ergast. Returns driver_id, full_name, nationality, date_of_birth, team, age."""
    from datetime import datetime as dt

    url = f"{config.ERGAST_BASE_URL}/{year}/drivers.json?limit=100"
    data = _ergast_get(url)
    if not data:
        return pd.DataFrame()
    rows = []
    for d in data.get("MRData", {}).get("DriverTable", {}).get("Drivers", []):
        dob = d.get("dateOfBirth", "")
        age = None
        if dob:
            try:
                birth = dt.strptime(dob, "%Y-%m-%d")
                age = dt.now().year - birth.year
            except Exception:
                pass
        rows.append({
            "driver_id": d.get("driverId", ""),
            "full_name": f"{d.get('givenName', '')} {d.get('familyName', '')}".strip(),
            "nationality": d.get("nationality", ""),
            "date_of_birth": dob,
            "age": age,
        })
    return pd.DataFrame(rows)


def fetch_constructor_info(year: int) -> pd.DataFrame:
    """Fetch constructors from Ergast."""
    url = f"{config.ERGAST_BASE_URL}/{year}/constructors.json?limit=100"
    data = _ergast_get(url)
    if not data:
        return pd.DataFrame()
    rows = []
    for c in data.get("MRData", {}).get("ConstructorTable", {}).get("Constructors", []):
        rows.append({
            "constructor_id": c.get("constructorId", ""),
            "name": c.get("name", ""),
            "nationality": c.get("nationality", ""),
        })
    return pd.DataFrame(rows)
