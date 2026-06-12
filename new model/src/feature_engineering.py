"""
F1 2026 Race Predictor — Feature engineering.
All features from fetched data only. No leakage. Rolling features use shift(1).
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

import config
from src.scheduler import get_circuit_info, get_current_schedule
from src.utils import check_leakage, impute_missing_features


def _load_session_csv(year: int, round_number: int, session_type: str, suffix: str) -> Optional[pd.DataFrame]:
    """Load session CSV if exists."""
    p = Path(config.RAW_DATA_DIR) / "sessions" / f"{year}_R{round_number}_{session_type}_{suffix}.csv"
    if p.exists():
        return pd.read_csv(p)
    return None


def _driver_id_from_quali_row(row: pd.Series) -> str:
    """Derive driver_id from quali row when DriverId is empty (matches historical format)."""
    if "LastName" in row.index and pd.notna(row.get("LastName")) and str(row.get("LastName", "")).strip():
        last = str(row["LastName"]).strip()
        if last == "Verstappen":
            return "max_verstappen"
        if last == "Lindblad":
            return "arvid_lindblad"
        return last.lower().replace(" ", "_")
    return str(row.get("Driver", row.get("Abbreviation", "")))


def _load_ergast_historical() -> pd.DataFrame:
    """Load historical results from Ergast cache."""
    p = Path(config.RAW_DATA_DIR) / "ergast" / "historical_results.csv"
    if not p.exists():
        return pd.DataFrame()
    return pd.read_csv(p)


def _load_results() -> pd.DataFrame:
    """
    Load all race results: historical (Ergast) + 2026 session race CSVs.
    Returns df with columns: year, round, driver_id, final_position, points_scored, constructor_id, grid_position.
    """
    rows = []
    hist = _load_ergast_historical()
    if not hist.empty:
        h = hist.copy()
        h = h.rename(columns={"position": "final_position", "points": "points_scored"})
        h["final_position"] = pd.to_numeric(h["final_position"], errors="coerce")
        h.loc[h["final_position"].isna(), "final_position"] = config.DNF_POSITION
        h["grid_position"] = h.get("grid", np.nan)
        rows.append(h[["year", "round", "driver_id", "constructor_id", "final_position", "points_scored", "grid_position"]])
    sessions_dir = Path(config.RAW_DATA_DIR) / "sessions"
    if sessions_dir.exists():
        for p in sessions_dir.glob(f"{config.CURRENT_SEASON}_R*_R_results.csv"):
            try:
                r = int(p.stem.split("_R")[1].split("_")[0])
            except (ValueError, IndexError):
                continue
            res = pd.read_csv(p)
            driver_col = "DriverId" if "DriverId" in res.columns else "Driver"
            if driver_col not in res.columns:
                continue
            res["driver_id"] = res[driver_col].astype(str)
            team_col = "TeamId" if "TeamId" in res.columns else "TeamName"
            if team_col in res.columns:
                raw = res[team_col].astype(str).str.lower().str.replace(" ", "_", regex=False)
                const_map = {"red_bull_racing": "red_bull", "haas_f1_team": "haas", "racing_bulls": "rb"}
                res["constructor_id"] = raw.replace(const_map)
            else:
                res["constructor_id"] = ""
            pos_col = "Position" if "Position" in res.columns else "ClassifiedPosition"
            res["final_position"] = pd.to_numeric(res.get(pos_col, np.nan), errors="coerce")
            res.loc[res["final_position"].isna(), "final_position"] = config.DNF_POSITION
            res["points_scored"] = pd.to_numeric(res.get("Points", 0), errors="coerce").fillna(0)
            res["grid_position"] = pd.to_numeric(res.get("GridPosition", np.nan), errors="coerce")
            res["year"] = config.CURRENT_SEASON
            res["round"] = r
            rows.append(res[["year", "round", "driver_id", "constructor_id", "final_position", "points_scored", "grid_position"]])
    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True)


def _build_qualifying_features(year: int, round_number: int) -> pd.DataFrame:
    """Group A: Qualifying/Grid features."""
    res = _load_session_csv(year, round_number, "Q", "results")
    if res is None:
        laps = _load_session_csv(year, round_number, "Q", "laps")
        if laps is None or laps.empty:
            return pd.DataFrame()
        driver_col = "Driver" if "Driver" in laps.columns else "DriverNumber"
        res = laps.groupby(driver_col).agg({"LapTime": "min"}).reset_index()
        res["GridPosition"] = res["LapTime"].rank(method="min").astype(int)
        res["Driver"] = res[driver_col]

    if "Driver" not in res.columns:
        res["Driver"] = res.get("DriverNumber", res.get("Abbreviation", res.iloc[:, 0]))
    # driver_id: prefer DriverId when populated, else derive from LastName (matches historical/race format)
    if "DriverId" in res.columns:
        raw = res["DriverId"].astype(str).str.strip()
        res["driver_id"] = raw.where((raw != "") & (raw.str.lower() != "nan"))
        res["driver_id"] = res["driver_id"].fillna(res.apply(_driver_id_from_quali_row, axis=1))
    elif "LastName" in res.columns:
        res["driver_id"] = res.apply(_driver_id_from_quali_row, axis=1)
    else:
        res["driver_id"] = res["Driver"].astype(str)
    res["driver_id"] = res["driver_id"].astype(str)
    if "GridPosition" not in res.columns and "Position" in res.columns:
        res["GridPosition"] = res["Position"]
    elif "GridPosition" not in res.columns:
        res["GridPosition"] = range(1, len(res) + 1)
    # Use Position when GridPosition is NaN (e.g. empty column in quali CSV)
    grid_raw = pd.to_numeric(res["GridPosition"], errors="coerce")
    if grid_raw.isna().any() and "Position" in res.columns:
        pos_raw = pd.to_numeric(res["Position"], errors="coerce")
        res["GridPosition"] = grid_raw.fillna(pos_raw)

    # Handle NaN in GridPosition (e.g. drivers who didn't set a time)
    grid_pos = pd.to_numeric(res["GridPosition"], errors="coerce")
    res["grid_position"] = grid_pos.fillna(grid_pos.max() + 1 if grid_pos.notna().any() else 22).astype(int)
    res["grid_position_squared"] = res["grid_position"] ** 2
    res["gap_to_pole_ms"] = np.nan  # Would need pole time
    res["q_session_eliminated"] = 3
    res["front_row_flag"] = (res["grid_position"] <= 2).astype(int)
    res["top5_grid_flag"] = (res["grid_position"] <= 5).astype(int)
    res["top10_grid_flag"] = (res["grid_position"] <= 10).astype(int)

    # Constructor from Team/TeamName column (for prediction round when race results not used)
    out_cols = ["driver_id", "grid_position", "grid_position_squared", "gap_to_pole_ms",
                "q_session_eliminated", "front_row_flag", "top5_grid_flag", "top10_grid_flag"]
    # Prefer TeamId when populated, else TeamName (quali CSV often has empty TeamId)
    team_col = None
    for c in ["TeamId", "Team", "TeamName", "Constructor"]:
        if c in res.columns and res[c].notna().any() and (res[c].astype(str).str.strip() != "").any():
            team_col = c
            break
    if team_col is not None:
        raw = res[team_col].astype(str).str.lower().str.replace(" ", "_", regex=False)
        # Normalize to match historical/race format
        const_map = {"red_bull_racing": "red_bull", "haas_f1_team": "haas", "racing_bulls": "rb"}
        res["constructor_id"] = raw.replace(const_map)
        out_cols.append("constructor_id")

    return res[out_cols]


def _build_practice_features(year: int, round_number: int) -> pd.DataFrame:
    """Group B: Practice session features."""
    dfs = []
    for stype, sname in [("FP1", "fp1"), ("FP2", "fp2"), ("FP3", "fp3")]:
        laps = _load_session_csv(year, round_number, stype, "laps")
        if laps is None or laps.empty:
            continue
        driver_col = "Driver" if "Driver" in laps.columns else "DriverNumber"
        if driver_col not in laps.columns:
            continue
        if "LapTime" not in laps.columns:
            continue
        laps = laps.copy()
        laps["LapTime_s"] = pd.to_timedelta(laps["LapTime"]).dt.total_seconds()
        median_per_driver = laps.groupby(driver_col)["LapTime_s"].transform("median")
        laps["valid"] = laps["LapTime_s"] <= median_per_driver * 1.07
        fastest = laps[laps["valid"]].groupby(driver_col).agg({
            "LapTime_s": "min",
            "LapNumber": "count",
        }).reset_index()
        fastest[f"{sname}_pace_rank"] = fastest["LapTime_s"].rank(method="min").astype(int)
        fastest[f"{sname}_laps_completed"] = fastest["LapNumber"]
        fastest["driver_id"] = fastest[driver_col].astype(str)
        dfs.append(fastest[["driver_id", f"{sname}_pace_rank", f"{sname}_laps_completed"]])

    if not dfs:
        return pd.DataFrame()

    out = dfs[0]
    for d in dfs[1:]:
        out = out.merge(d, on="driver_id", how="outer")

    # FP2 long run - from laps if available
    fp2_laps = _load_session_csv(year, round_number, "FP2", "laps")
    if fp2_laps is not None and not fp2_laps.empty and "LapTime" in fp2_laps.columns:
        driver_col = "Driver" if "Driver" in fp2_laps.columns else "DriverNumber"
        fp2_laps = fp2_laps.copy()
        fp2_laps["LapTime_s"] = pd.to_timedelta(fp2_laps["LapTime"]).dt.total_seconds()
        long_run = fp2_laps[fp2_laps["LapNumber"] >= 5]
        if not long_run.empty:
            median_per_driver = long_run.groupby(driver_col)["LapTime_s"].transform("median")
            valid = long_run["LapTime_s"] <= median_per_driver * 1.07
            fp2_stats = long_run[valid].groupby(driver_col).agg({
                "LapTime_s": ["mean", "count"],
            })
            fp2_stats.columns = ["fp2_long_run_avg_s", "fp2_laps_count"]
            fp2_stats = fp2_stats.reset_index()
            fp2_stats["fp2_long_run_rank"] = fp2_stats["fp2_long_run_avg_s"].rank(method="min").astype(int)
            fp2_stats["driver_id"] = fp2_stats[driver_col].astype(str)
            out = out.merge(
                fp2_stats[["driver_id", "fp2_long_run_avg_s", "fp2_long_run_rank"]],
                on="driver_id", how="left"
            )
            if "fp2_laps_completed" not in out.columns and "fp2_laps_count" in fp2_stats.columns:
                out = out.merge(fp2_stats[["driver_id", "fp2_laps_count"]], on="driver_id", how="left")
                out["fp2_laps_completed"] = out.get("fp2_laps_count", out.get("fp2_laps_completed", np.nan))
        out["fp2_tire_deg_rate"] = np.nan  # Complex to compute from CSV

    out["fp_avg_pace_rank"] = out[[c for c in out.columns if "pace_rank" in c]].mean(axis=1)
    out["red_flags_caused_fp_total"] = 0

    return out


def _build_sprint_features(year: int, round_number: int) -> pd.DataFrame:
    """Group C: Sprint features (sprint weekends only)."""
    sq = _load_session_csv(year, round_number, "SQ", "results")
    sr = _load_session_csv(year, round_number, "S", "results")
    if sq is None and sr is None:
        return pd.DataFrame()
    out = pd.DataFrame()
    if sq is not None and not sq.empty:
        driver_col = "Driver" if "Driver" in sq.columns else "DriverNumber"
        sq["driver_id"] = sq[driver_col].astype(str)
        sq["sprint_quali_position"] = sq.get("Position", sq.get("GridPosition", range(1, len(sq) + 1)))
        out = sq[["driver_id", "sprint_quali_position"]].copy()
    if sr is not None and not sr.empty:
        driver_col = "Driver" if "Driver" in sr.columns else "DriverNumber"
        sr["driver_id"] = sr[driver_col].astype(str)
        sr["sprint_race_finish"] = sr.get("Position", sr.get("GridPosition", range(1, len(sr) + 1)))
        if not out.empty:
            out = out.merge(sr[["driver_id", "sprint_race_finish"]], on="driver_id", how="outer")
        else:
            out = sr[["driver_id", "sprint_race_finish"]].copy()
    if "sprint_quali_position" in out.columns and "sprint_race_finish" in out.columns:
        out["sprint_positions_gained"] = out["sprint_quali_position"].astype(float) - out["sprint_race_finish"].astype(float)
    out["sprint_race_points"] = 0  # Would need points from results
    return out


def _build_rolling_2026_features(df: pd.DataFrame, current_round: int) -> pd.DataFrame:
    """Group D: 2026 season rolling features. CRITICAL: shift(1) before rolling."""
    df = df.copy()
    df_2026 = df[df["year"] == config.CURRENT_SEASON].copy()
    if df_2026.empty or "final_position" not in df_2026.columns:
        for c in ["points_last_race", "finish_position_last_race", "avg_finish_last3_races",
                  "avg_finish_last5_races", "dnf_count_2026", "positions_gained_last_race",
                  "avg_positions_gained_2026", "team_avg_finish_2026", "team_dnf_rate_2026",
                  "driver_consistency_score"]:
            if c not in df.columns:
                df[c] = np.nan
        return df

    df_2026["points_scored"] = pd.to_numeric(df_2026.get("points_scored", 0), errors="coerce").fillna(0)
    df_2026["final_position"] = pd.to_numeric(df_2026["final_position"], errors="coerce")
    df_2026 = df_2026.sort_values(["driver_id", "round"])

    roll_rows = []
    for driver_id, grp in df_2026.groupby("driver_id"):
        grp = grp.sort_values("round").reset_index(drop=True)
        shifted_pos = grp["final_position"].shift(1)
        shifted_pts = grp["points_scored"].shift(1)
        dnf_shifted = (grp["final_position"] == config.DNF_POSITION).astype(int).shift(1).cumsum()
        for idx in range(len(grp)):
            rnd = grp["round"].iloc[idx]
            roll_rows.append({
                "driver_id": driver_id,
                "round": rnd,
                "year": config.CURRENT_SEASON,
                "points_last_race": shifted_pts.iloc[idx] if idx < len(shifted_pts) else np.nan,
                "finish_position_last_race": shifted_pos.iloc[idx] if idx < len(shifted_pos) else np.nan,
                "avg_finish_last3_races": shifted_pos.iloc[: idx + 1].rolling(3, min_periods=1).mean().iloc[-1] if idx >= 0 else np.nan,
                "avg_finish_last5_races": shifted_pos.iloc[: idx + 1].rolling(5, min_periods=1).mean().iloc[-1] if idx >= 0 else np.nan,
                "dnf_count_2026": dnf_shifted.iloc[idx] if idx < len(dnf_shifted) else 0,
            })
            if "grid_position" in grp.columns:
                pg = grp["grid_position"].astype(float) - grp["final_position"].astype(float)
                pg_shifted = pg.shift(1)
                roll_rows[-1]["positions_gained_last_race"] = pg_shifted.iloc[idx] if idx < len(pg_shifted) else np.nan
                roll_rows[-1]["avg_positions_gained_2026"] = pg_shifted.iloc[: idx + 1].rolling(10, min_periods=1).mean().iloc[-1] if idx >= 0 else np.nan
            else:
                roll_rows[-1]["positions_gained_last_race"] = np.nan
                roll_rows[-1]["avg_positions_gained_2026"] = np.nan
            roll_rows[-1]["team_avg_finish_2026"] = np.nan
            roll_rows[-1]["team_dnf_rate_2026"] = np.nan
            roll_rows[-1]["driver_consistency_score"] = shifted_pos.iloc[: idx + 1].rolling(5, min_periods=1).std().iloc[-1] if idx >= 0 else np.nan

    if roll_rows:
        roll_df = pd.DataFrame(roll_rows)
        merge_cols = ["driver_id", "round", "year"]
        df = df.drop(columns=[c for c in ["points_last_race", "finish_position_last_race", "avg_finish_last3_races",
                  "avg_finish_last5_races", "dnf_count_2026", "positions_gained_last_race",
                  "avg_positions_gained_2026", "team_avg_finish_2026", "team_dnf_rate_2026",
                  "driver_consistency_score"] if c in df.columns], errors="ignore")
        df = df.merge(roll_df, on=merge_cols, how="left")
    for c in ["points_last_race", "finish_position_last_race", "avg_finish_last3_races",
              "avg_finish_last5_races", "dnf_count_2026", "positions_gained_last_race",
              "avg_positions_gained_2026", "team_avg_finish_2026", "team_dnf_rate_2026",
              "driver_consistency_score"]:
        if c not in df.columns:
            df[c] = np.nan
    return df


def _build_historical_features(df: pd.DataFrame) -> pd.DataFrame:
    """Group E: Historical features from Ergast."""
    hist = _load_ergast_historical()
    if hist.empty:
        return df

    # Driver career avg at circuit
    circuit_avg = hist.groupby(["driver_id", "circuit_id"])["position"].apply(
        lambda x: pd.to_numeric(x, errors="coerce").mean()
    ).reset_index()
    circuit_avg.columns = ["driver_id", "circuit_id", "driver_career_avg_at_circuit"]
    circuit_best = hist.groupby(["driver_id", "circuit_id"])["position"].apply(
        lambda x: pd.to_numeric(x, errors="coerce").min()
    ).reset_index()
    circuit_best.columns = ["driver_id", "circuit_id", "driver_best_result_at_circuit"]

    # Driver info - experience, age, rookie
    try:
        from src.fetcher import fetch_driver_info
        drivers_2026 = fetch_driver_info(config.CURRENT_SEASON)
        if not drivers_2026.empty:
            df = df.merge(drivers_2026[["driver_id", "age"]], on="driver_id", how="left", suffixes=("", "_dup"))
            if "age_dup" in df.columns:
                df["driver_age"] = df["age"].fillna(df["age_dup"])
            else:
                df["driver_age"] = df.get("age", np.nan)
            df["driver_experience_years"] = np.nan  # Would need debut year from Ergast
            df["is_rookie_flag"] = 0
    except Exception:
        df["driver_age"] = np.nan
        df["driver_experience_years"] = np.nan
        df["is_rookie_flag"] = 0

    # Constructor avg at circuit (2023-2025)
    hist_3yr = hist[hist["year"].isin([2023, 2024, 2025])]
    if not hist_3yr.empty:
        const_circuit = hist_3yr.groupby(["constructor_id", "circuit_id"])["position"].apply(
            lambda x: pd.to_numeric(x, errors="coerce").mean()
        ).reset_index()
        const_circuit.columns = ["constructor_id", "circuit_id", "constructor_avg_at_circuit_3yr"]
        df = df.merge(const_circuit, on=["constructor_id", "circuit_id"], how="left")

    # 2025 championship positions - from standings
    standings_2025 = Path(config.RAW_DATA_DIR) / "ergast" / "driver_standings_2025.json"
    if standings_2025.exists():
        with open(standings_2025) as f:
            data = json.load(f)
        # Parse and merge
        pass  # Structure varies

    df["driver_2025_championship_pos"] = np.nan
    df["constructor_2025_championship_pos"] = np.nan
    return df


def _build_circuit_features(df: pd.DataFrame, schedule: Any) -> pd.DataFrame:
    """Group F: Circuit features from FastF1 schedule."""
    df = df.copy()
    df["is_street_circuit"] = 0
    df["circuit_lap_count"] = np.nan
    df["circuit_length_km"] = np.nan
    df["circuit_type_encoded"] = 0

    for round_num in df["round"].unique():
        info = get_circuit_info(int(round_num), schedule)
        mask = df["round"] == round_num
        df.loc[mask, "is_street_circuit"] = 1 if info.get("is_street_circuit") else 0
        df.loc[mask, "circuit_lap_count"] = info.get("lap_count")
        df.loc[mask, "circuit_length_km"] = info.get("circuit_length_km")
        # Label encode circuit_id
        cid = info.get("circuit_id", "")
        df.loc[mask, "circuit_type_encoded"] = hash(cid) % 1000 if cid else 0

    return df


def build_features(current_round: int) -> None:
    """
    Master function. Build feature dataset from all fetched data.
    Saves to data/processed/features_master.csv.
    No leakage: final_position only for completed races; rolling features shifted.
    """
    schedule = get_current_schedule()
    year = config.CURRENT_SEASON

    # Strict leakage guard — never show current round result to features
    results_df = _load_results()
    current_season = config.CURRENT_SEASON
    results_for_features = results_df[
        (results_df["year"] < current_season)
        | ((results_df["year"] == current_season) & (results_df["round"] < current_round))
    ]
    # From this point, only use results_for_features, never results_df directly for feature building

    # Get driver list from qualifying or Ergast
    drivers_2026 = []
    try:
        from src.fetcher import fetch_driver_info
        di = fetch_driver_info(year)
        if not di.empty:
            drivers_2026 = di["driver_id"].tolist()
    except Exception:
        pass

    rows = []
    # 2026 rounds 1..current_round
    for r in range(1, current_round + 1):
        quali = _build_qualifying_features(year, r)
        if quali.empty:
            # No quali yet - use driver list from Ergast
            if drivers_2026:
                base = pd.DataFrame({"driver_id": drivers_2026})
            else:
                continue
        else:
            base = quali[["driver_id"]].drop_duplicates()

        base["year"] = year
        base["round"] = r

        # Merge quali
        if not quali.empty:
            base = base.merge(quali, on="driver_id", how="left")

        # Merge practice
        practice = _build_practice_features(year, r)
        if not practice.empty:
            base = base.merge(practice, on="driver_id", how="left")

        # Merge sprint
        sprint = _build_sprint_features(year, r)
        if not sprint.empty:
            base = base.merge(sprint, on="driver_id", how="left")

        # Grid vs FP2 pace delta
        if "grid_position" in base.columns and "fp2_long_run_rank" in base.columns:
            base["grid_vs_fp2_pace_delta"] = base["grid_position"].astype(float) - base["fp2_long_run_rank"].astype(float)
        else:
            base["grid_vs_fp2_pace_delta"] = np.nan

        # Constructor and race results — LEAKAGE FIX: use only results_for_features (round < current_round)
        if r < current_round:
            # Completed round: merge race results from results_for_features
            res = results_for_features[(results_for_features["year"] == year) & (results_for_features["round"] == r)]
            if not res.empty:
                res_merge = res[["driver_id", "final_position", "points_scored", "constructor_id", "grid_position"]].drop_duplicates(subset=["driver_id"])
                base = base.drop(columns=["constructor_id", "grid_position"], errors="ignore").merge(res_merge, on="driver_id", how="left")
                base["constructor_id"] = base["constructor_id"].fillna("")
            else:
                if "constructor_id" in base.columns:
                    base["constructor_id"] = base["constructor_id"].fillna("")
                else:
                    base["constructor_id"] = ""
                base["final_position"] = np.nan
                base["points_scored"] = np.nan
        else:
            # Prediction round (r == current_round): NO race data — prevent leakage
            base["final_position"] = np.nan
            base["points_scored"] = np.nan
            # constructor_id from quali (already merged if quali had Team)
            if "constructor_id" not in base.columns:
                base["constructor_id"] = ""

        if "constructor_id" not in base.columns:
            base["constructor_id"] = ""

        rows.append(base)

    # Historical data
    hist = _load_ergast_historical()
    if not hist.empty:
        for (y, r), grp in hist.groupby(["year", "round"]):
            if y not in config.HISTORICAL_SEASONS:
                continue
            base = grp[["driver_id", "constructor_id", "position", "points", "circuit_id"]].copy()
            base = base.rename(columns={"position": "final_position", "points": "points_scored"})
            # Encode position: numeric or DNF/DNS
            base["final_position"] = pd.to_numeric(base["final_position"], errors="coerce")
            base.loc[base["final_position"].isna(), "final_position"] = config.DNF_POSITION
            base["year"] = y
            base["round"] = r
            base["grid_position"] = grp.get("grid", np.nan)
            rows.append(base)

    if not rows:
        logging.warning("No feature rows built")
        return

    df = pd.concat(rows, ignore_index=True)
    df["circuit_id"] = df.get("circuit_id", "")
    # Fill circuit_id for 2026 from schedule
    for r in range(1, current_round + 1):
        info = get_circuit_info(r, schedule)
        cid = info.get("circuit_id", "")
        mask = (df["year"] == year) & (df["round"] == r)
        df.loc[mask, "circuit_id"] = cid

    # Rolling features (shifted)
    df = _build_rolling_2026_features(df, current_round)

    # Historical features
    df = _build_historical_features(df)

    # Circuit features
    df = _build_circuit_features(df, schedule)

    # For prediction rows (current_round, no race yet): drop final_position from features
    feature_cols = [c for c in df.columns if c not in [
        config.TARGET_COLUMN, "year", "round", "driver_id", "constructor_id", "circuit_id"
    ] and not c.startswith("points_scored")]

    # Leakage check: ensure we're not using final_position or points for current race as feature
    predict_mask = (df["year"] == year) & (df["round"] == current_round)
    if predict_mask.any():
        predict_df = df.loc[predict_mask].copy()
        check_leakage(predict_df, results_df, current_round, current_season, feature_cols)

    # Impute
    df = impute_missing_features(df)

    out_path = Path(config.PROCESSED_DATA_DIR) / "features_master.csv"
    df.to_csv(out_path, index=False)
    logging.info("Saved features to %s (%d rows)", out_path, len(df))
