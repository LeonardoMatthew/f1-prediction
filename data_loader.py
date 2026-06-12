"""
Data loader for F1 2026 Melbourne GP prediction.

Fetches historical Australia GP data (2021-2025) from fastf1 (race, qualifying, practice),
with CSV fallback. Also loads 2026 pre-season testing data.
"""

import json
import os
import warnings
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)

UNIFIED_COLUMNS = [
    "Year", "Driver", "DriverNumber", "Constructor", "GridPosition", "Position",
    "BestLapTime_s", "MeanLapTime_s", "FP2_BestLap_s", "FP2_LongRunPace_s",
    "FP2_Laps", "Q3_Made", "GapToPole_s", "TotalPracticeLaps",
]


def _timedelta_to_seconds(td) -> Optional[float]:
    """Convert pandas Timedelta / timedelta to seconds, or return None."""
    if pd.isna(td) or td is None or td is pd.NaT:
        return None
    try:
        return td.total_seconds()
    except Exception:
        return None


def _load_session_safe(year: int, event: str, session_id: str):
    """Try loading a fastf1 session; return None on failure."""
    try:
        import fastf1
        session = fastf1.get_session(year, event, session_id)
        session.load()
        if session.results is None or len(session.results) == 0:
            print(f"  [WARN] Empty results for {year} {event} {session_id}")
            return None
        return session
    except Exception as e:
        print(f"  [WARN] Failed to load {year} {event} {session_id}: {e}")
        return None


def _extract_race_data(session) -> pd.DataFrame:
    """Extract race results from a loaded session."""
    results = session.results
    rows = []
    for _, r in results.iterrows():
        pos = r.get("Position")
        if pd.isna(pos):
            continue
        rows.append({
            "Driver": r.get("Abbreviation", r.get("FullName", "Unknown")),
            "DriverNumber": str(r.get("DriverNumber", "")),
            "Constructor": r.get("TeamName", "Unknown"),
            "GridPosition": float(r.get("GridPosition", np.nan)),
            "Position": float(pos),
        })
    return pd.DataFrame(rows)


def _extract_qualifying_data(session) -> pd.DataFrame:
    """Extract qualifying info: Q3 made, gap to pole."""
    results = session.results
    rows = []
    q3_times = results.get("Q3")
    pole_time = None

    if q3_times is not None:
        valid_q3 = [_timedelta_to_seconds(t) for t in q3_times if _timedelta_to_seconds(t) is not None and _timedelta_to_seconds(t) > 0]
        if valid_q3:
            pole_time = min(valid_q3)

    for _, r in results.iterrows():
        driver = r.get("Abbreviation", r.get("FullName", "Unknown"))
        q3_time = _timedelta_to_seconds(r.get("Q3"))
        q3_made = 1 if (q3_time is not None and q3_time > 0) else 0

        gap_to_pole = None
        if pole_time and q3_time and q3_time > 0:
            gap_to_pole = q3_time - pole_time
        elif pole_time:
            q2_time = _timedelta_to_seconds(r.get("Q2"))
            q1_time = _timedelta_to_seconds(r.get("Q1"))
            best_q = q2_time or q1_time
            if best_q and best_q > 0:
                gap_to_pole = best_q - pole_time

        rows.append({
            "Driver": driver,
            "Q3_Made": q3_made,
            "GapToPole_s": gap_to_pole,
        })
    return pd.DataFrame(rows)


def _extract_practice_data(session, session_name: str = "FP2") -> pd.DataFrame:
    """Extract practice session stats per driver."""
    rows = []
    try:
        laps = session.laps
        if laps is None or len(laps) == 0:
            return pd.DataFrame()

        drivers = laps["Driver"].unique()
        for drv in drivers:
            drv_laps = laps[laps["Driver"] == drv].copy()
            lap_times = drv_laps["LapTime"].dropna().apply(_timedelta_to_seconds)
            lap_times = pd.to_numeric(lap_times, errors="coerce").dropna()
            lap_times = lap_times[lap_times > 0]

            best_lap = lap_times.min() if len(lap_times) > 0 else None
            total_laps = len(drv_laps)

            long_run_pace = None
            if len(lap_times) >= 5:
                sorted_times = lap_times.sort_values()
                mid_times = sorted_times.iloc[2:-2] if len(sorted_times) > 4 else sorted_times
                long_run_pace = mid_times.mean()

            prefix = session_name
            rows.append({
                "Driver": drv,
                f"{prefix}_BestLap_s": best_lap,
                f"{prefix}_LongRunPace_s": long_run_pace,
                f"{prefix}_Laps": total_laps,
            })
    except Exception as e:
        print(f"  [WARN] Could not extract practice data: {e}")
    return pd.DataFrame(rows)


def _load_csv_fallback(year: int, fallback_dir: str) -> Optional[pd.DataFrame]:
    """Try loading local CSV fallback data for a given year."""
    base = Path(fallback_dir)
    race_file = base / f"australia_{year}_race.csv"
    if race_file.exists():
        print(f"  [CSV] Loading {race_file}")
        df = pd.read_csv(race_file)
        df["Year"] = year
        return df
    return None


def load_australia_gp_data(
    years: list[int] = None,
    fallback_dir: str = "local_data",
) -> pd.DataFrame:
    """
    Load historical Australia GP data for the given years.
    Tries fastf1 first (race + qualifying + practice), falls back to local CSVs.
    """
    if years is None:
        years = [2021, 2022, 2023, 2024, 2025]

    all_rows = []

    for year in years:
        print(f"\n  Loading {year} Australia GP...")

        race_session = _load_session_safe(year, "Australia", "R")
        race_df = None
        if race_session:
            race_df = _extract_race_data(race_session)

        if race_df is None or len(race_df) == 0:
            csv_df = _load_csv_fallback(year, fallback_dir)
            if csv_df is not None and len(csv_df) > 0:
                race_df = csv_df
            else:
                print(f"  [SKIP] No data available for {year}")
                continue

        race_df["Year"] = year

        quali_session = _load_session_safe(year, "Australia", "Q")
        if quali_session:
            quali_df = _extract_qualifying_data(quali_session)
            if len(quali_df) > 0:
                race_df = race_df.merge(quali_df, on="Driver", how="left")

        fp2_session = _load_session_safe(year, "Australia", "FP2")
        if fp2_session:
            fp2_df = _extract_practice_data(fp2_session, "FP2")
            if len(fp2_df) > 0:
                race_df = race_df.merge(fp2_df, on="Driver", how="left")

        best_laps = []
        mean_laps = []
        total_practice = []
        for _, row in race_df.iterrows():
            drv = row["Driver"]
            if race_session:
                try:
                    rlaps = race_session.laps
                    drv_race_laps = rlaps[rlaps["Driver"] == drv]["LapTime"].dropna().apply(_timedelta_to_seconds)
                    drv_race_laps = drv_race_laps[drv_race_laps > 0]
                    best_laps.append(drv_race_laps.min() if len(drv_race_laps) > 0 else None)
                    mean_laps.append(drv_race_laps.mean() if len(drv_race_laps) > 0 else None)
                except Exception:
                    best_laps.append(None)
                    mean_laps.append(None)
            else:
                best_laps.append(row.get("BestLapTime_s"))
                mean_laps.append(row.get("MeanLapTime_s"))

            fp_total = row.get("FP2_Laps", 0) or 0
            total_practice.append(fp_total)

        race_df["BestLapTime_s"] = best_laps
        race_df["MeanLapTime_s"] = mean_laps
        race_df["TotalPracticeLaps"] = total_practice

        for col in UNIFIED_COLUMNS:
            if col not in race_df.columns:
                race_df[col] = np.nan

        all_rows.append(race_df[UNIFIED_COLUMNS])

    if not all_rows:
        print("[WARN] No historical data loaded, returning empty DataFrame")
        return pd.DataFrame(columns=UNIFIED_COLUMNS)

    result = pd.concat(all_rows, ignore_index=True)
    print(f"\n  Total historical rows: {len(result)}")
    return result


def load_testing_2026(path: str = "testing_2026.json") -> dict:
    """
    Load 2026 pre-season testing data.
    Prefers the curated JSON file (which has the by_team / by_driver structure
    that the model expects).  Falls back to fastf1 only if the JSON is missing.
    """
    if os.path.exists(path):
        print(f"  [JSON] Loading curated testing data from {path}")
        with open(path, "r") as f:
            testing_data = json.load(f)
        return testing_data

    testing_data = {}
    try:
        import fastf1
        for test_num in [1, 2]:
            for session_num in [1, 2, 3]:
                try:
                    session = fastf1.get_testing_session(2026, test_num, session_num)
                    session.load()
                    if session.laps is not None and len(session.laps) > 0:
                        laps = session.laps
                        for drv in laps["Driver"].unique():
                            drv_laps = laps[laps["Driver"] == drv]
                            lap_times = drv_laps["LapTime"].dropna().apply(_timedelta_to_seconds)
                            lap_times = lap_times[lap_times > 0]
                            team = drv_laps["Team"].iloc[0] if "Team" in drv_laps.columns else "Unknown"

                            key = drv
                            if key not in testing_data:
                                testing_data[key] = {
                                    "driver": drv,
                                    "team": team,
                                    "fastest_lap_seconds": float("inf"),
                                    "total_laps": 0,
                                    "top_speed_kmh": None,
                                }
                            if len(lap_times) > 0:
                                testing_data[key]["fastest_lap_seconds"] = min(
                                    testing_data[key]["fastest_lap_seconds"],
                                    lap_times.min(),
                                )
                            testing_data[key]["total_laps"] += len(drv_laps)
                except Exception:
                    pass

        if testing_data:
            fastest_overall = min(
                v["fastest_lap_seconds"] for v in testing_data.values()
                if v["fastest_lap_seconds"] < float("inf")
            )
            for v in testing_data.values():
                if v["fastest_lap_seconds"] < float("inf"):
                    v["gap_to_fastest"] = v["fastest_lap_seconds"] - fastest_overall
                else:
                    v["fastest_lap_seconds"] = None
                    v["gap_to_fastest"] = None
            print(f"  [OK] Loaded 2026 testing data from fastf1: {len(testing_data)} drivers")
            return testing_data
    except Exception as e:
        print(f"  [INFO] Could not load 2026 testing from fastf1: {e}")

    print(f"  [WARN] No 2026 testing data found (tried {path} and fastf1)")
    return {}


def load_2026_weekend_data(
    event: str = "Australia",
    fallback: str = "melbourne_2026_weekend.json",
) -> pd.DataFrame:
    """
    Load 2026 race weekend data (Qualifying + Practice) from fastf1.
    This gives us REAL 2026 car performance at the actual circuit —
    overcoming the black swan of regulation changes.

    Does NOT load the race itself (no data leakage).
    Falls back to a manual JSON file if fastf1 fails.
    """
    print(f"\n  Loading 2026 {event} weekend data (FP + Qualifying)...")

    quali_df = None
    fp2_df = None
    fp1_df = None
    fp3_df = None
    grid_positions = None

    quali_session = _load_session_safe(2026, event, "Q")
    if quali_session:
        quali_df = _extract_qualifying_data(quali_session)
        results = quali_session.results
        if results is not None and len(results) > 0:
            grid_rows = []
            for _, r in results.iterrows():
                driver = r.get("Abbreviation", r.get("FullName", "Unknown"))
                grid_rows.append({
                    "Driver": driver,
                    "DriverNumber": str(r.get("DriverNumber", "")),
                    "Constructor": r.get("TeamName", "Unknown"),
                    "GridPosition": float(r.get("Position", np.nan)),
                })
            grid_positions = pd.DataFrame(grid_rows)
            print(f"  [OK] Qualifying loaded: {len(grid_positions)} drivers")

    fp2_session = _load_session_safe(2026, event, "FP2")
    if fp2_session:
        fp2_df = _extract_practice_data(fp2_session, "FP2")
        if len(fp2_df) > 0:
            print(f"  [OK] FP2 loaded: {len(fp2_df)} drivers")

    fp1_session = _load_session_safe(2026, event, "FP1")
    if fp1_session:
        fp1_df = _extract_practice_data(fp1_session, "FP1")
        if len(fp1_df) > 0:
            print(f"  [OK] FP1 loaded: {len(fp1_df)} drivers")

    fp3_session = _load_session_safe(2026, event, "FP3")
    if fp3_session:
        fp3_df = _extract_practice_data(fp3_session, "FP3")
        if len(fp3_df) > 0:
            print(f"  [OK] FP3 loaded: {len(fp3_df)} drivers")

    if grid_positions is not None and len(grid_positions) > 0:
        weekend_df = grid_positions.copy()

        if quali_df is not None and len(quali_df) > 0:
            weekend_df = weekend_df.merge(quali_df, on="Driver", how="left")

        if fp2_df is not None and len(fp2_df) > 0:
            weekend_df = weekend_df.merge(fp2_df, on="Driver", how="left")

        total_practice = []
        for _, row in weekend_df.iterrows():
            fp_total = row.get("FP2_Laps", 0) or 0
            if fp1_df is not None and len(fp1_df) > 0:
                drv = row["Driver"]
                fp1_row = fp1_df[fp1_df["Driver"] == drv]
                if len(fp1_row) > 0:
                    fp_total += fp1_row.iloc[0].get("FP1_Laps", 0) or 0
            if fp3_df is not None and len(fp3_df) > 0:
                drv = row["Driver"]
                fp3_row = fp3_df[fp3_df["Driver"] == drv]
                if len(fp3_row) > 0:
                    fp_total += fp3_row.iloc[0].get("FP3_Laps", 0) or 0
            total_practice.append(fp_total)

        weekend_df["TotalPracticeLaps"] = total_practice

        if fp2_session:
            best_laps = []
            mean_laps = []
            try:
                laps = fp2_session.laps
                for _, row in weekend_df.iterrows():
                    drv = row["Driver"]
                    drv_laps = laps[laps["Driver"] == drv]["LapTime"].dropna().apply(_timedelta_to_seconds)
                    drv_laps = drv_laps[drv_laps > 0]
                    best_laps.append(drv_laps.min() if len(drv_laps) > 0 else None)
                    mean_laps.append(drv_laps.mean() if len(drv_laps) > 0 else None)
            except Exception:
                best_laps = [None] * len(weekend_df)
                mean_laps = [None] * len(weekend_df)
            weekend_df["BestLapTime_s"] = best_laps
            weekend_df["MeanLapTime_s"] = mean_laps
        else:
            weekend_df["BestLapTime_s"] = np.nan
            weekend_df["MeanLapTime_s"] = np.nan

        weekend_df["Year"] = 2026
        weekend_df["Position"] = np.nan

        for col in UNIFIED_COLUMNS:
            if col not in weekend_df.columns:
                weekend_df[col] = np.nan

        print(f"  [OK] 2026 weekend data assembled: {len(weekend_df)} drivers")
        return weekend_df[UNIFIED_COLUMNS]

    if os.path.exists(fallback):
        print(f"  [JSON] Loading weekend fallback from {fallback}")
        with open(fallback, "r") as f:
            fb_data = json.load(f)

        rows = []
        for entry in fb_data.get("drivers", []):
            rows.append({
                "Year": 2026,
                "Driver": entry["driver"],
                "DriverNumber": str(entry.get("number", "")),
                "Constructor": entry["constructor"],
                "GridPosition": float(entry.get("grid_position", 20)),
                "Position": np.nan,
                "BestLapTime_s": entry.get("fp2_best_lap_s"),
                "MeanLapTime_s": entry.get("fp2_mean_lap_s"),
                "FP2_BestLap_s": entry.get("fp2_best_lap_s"),
                "FP2_LongRunPace_s": entry.get("fp2_long_run_s"),
                "FP2_Laps": entry.get("fp2_laps", 15),
                "Q3_Made": entry.get("q3_made", 0),
                "GapToPole_s": entry.get("gap_to_pole_s", 5.0),
                "TotalPracticeLaps": entry.get("total_practice_laps", 30),
            })
        weekend_df = pd.DataFrame(rows)

        for col in UNIFIED_COLUMNS:
            if col not in weekend_df.columns:
                weekend_df[col] = np.nan

        print(f"  [OK] Weekend fallback loaded: {len(weekend_df)} drivers")
        return weekend_df[UNIFIED_COLUMNS]

    print(f"  [WARN] No 2026 weekend data available (tried fastf1 and {fallback})")
    return pd.DataFrame(columns=UNIFIED_COLUMNS)


if __name__ == "__main__":
    import fastf1
    fastf1.Cache.enable_cache("./cache")

    print("Testing data loader...")
    df = load_australia_gp_data([2024])
    print(df.head())
    print(df.dtypes)
