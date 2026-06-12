"""
F1 2026 Race Predictor — Schedule and session state detection.
Auto-detects current round and which sessions have finished.
"""

import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional

import config

# In-memory cache for schedule
_schedule_cache: Optional[Any] = None


def get_current_schedule() -> Any:
    """
    Fetch the full 2026 F1 calendar from FastF1.
    Returns a DataFrame-like EventSchedule with all rounds, circuit names, session dates.
    Uses fastf1.get_event_schedule(2026). Falls back to 2025 if 2026 not available.
    """
    global _schedule_cache
    if _schedule_cache is not None:
        return _schedule_cache

    try:
        import fastf1

        cache_path = __import__("pathlib").Path(config.FASTF1_CACHE_DIR)
        cache_path.mkdir(parents=True, exist_ok=True)
        fastf1.Cache.enable_cache(str(cache_path))

        schedule = fastf1.get_event_schedule(config.CURRENT_SEASON)

        # Fallback: if 2026 schedule empty or error, use 2025 for development
        if schedule is None or (hasattr(schedule, "__len__") and len(schedule) == 0):
            logging.warning(
                "2026 schedule not available, falling back to 2025 for development"
            )
            schedule = fastf1.get_event_schedule(2025)

        _schedule_cache = schedule
        return schedule
    except Exception as e:
        logging.error("Failed to fetch schedule: %s", e)
        raise


def detect_current_round(schedule: Any) -> int:
    """
    Compare today's date (datetime.now()) against the schedule.
    Return the round number of the NEXT upcoming race (Sunday race date > today).
    If a race weekend is currently ongoing, return that round.
    If all races in past, return last round.
    """
    now = datetime.now(timezone.utc)

    # Handle EventSchedule - iterate rounds (skip testing round 0)
    rounds = []
    for idx in range(len(schedule)):
        rnd = idx + 1
        try:
            event = schedule.get_event_by_round(rnd)
        except (ValueError, KeyError):
            continue
        if event is None:
            continue
        try:
            race_date = event.get_session_date("R", utc=True)
            if race_date is not None:
                # Make timezone-aware if needed
                if race_date.tzinfo is None:
                    race_date = race_date.replace(tzinfo=timezone.utc)
                rounds.append((rnd, race_date))
        except (ValueError, KeyError, AttributeError):
            continue

    if not rounds:
        logging.warning("No rounds found in schedule, defaulting to round 1")
        return 1

    # Sort by date
    rounds.sort(key=lambda x: x[1])

    # Find next upcoming race (or current weekend)
    for round_num, race_date in rounds:
        # Add 2 hour buffer - if we're within 2 hours after race, still "current"
        if race_date + timedelta(hours=2) > now:
            logging.info(
                "Detected current round: %d (race date: %s)",
                round_num,
                race_date,
            )
            return round_num

    # All races in past - return last round
    last_round = rounds[-1][0]
    logging.info("All races in past, using last round: %d", last_round)
    return last_round


def _is_sprint_weekend(round_number: int, schedule: Any) -> bool:
    """
    Detect sprint weekends automatically from FastF1 schedule.
    Check if the event has a Sprint session in its session list.
    """
    try:
        import fastf1

        event = fastf1.get_event(config.CURRENT_SEASON, round_number)
        session_names = [event.get_session_name(i) for i in range(1, 6)]
        return any("sprint" in (s or "").lower() for s in session_names)
    except Exception:
        return False


def get_session_status(
    round_number: int,
    schedule: Any,
    force_all_done: bool = False,
) -> Dict[str, Any]:
    """
    For the detected round, check which sessions have already finished
    by comparing session end times to datetime.now().
    Returns dict with fp1_done, fp2_done, fp3_done, sprint_quali_done,
    sprint_race_done, qualifying_done, race_done, previous_race_done,
    is_sprint_weekend.
    Uses 2 hour buffer after session start to determine if finished.
    If force_all_done=True, marks all sessions as completed (used by simulate.py).
    """
    if force_all_done:
        is_sprint = _is_sprint_weekend(round_number, schedule)
        return {
            "fp1_done": True,
            "fp2_done": True,
            "fp3_done": not is_sprint,
            "sprint_quali_done": True if is_sprint else None,
            "sprint_race_done": True if is_sprint else None,
            "qualifying_done": True,
            "race_done": True,
            "previous_race_done": round_number > 1,
            "is_sprint_weekend": is_sprint,
        }

    now = datetime.now(timezone.utc)
    buffer = timedelta(hours=2)

    try:
        event = schedule.get_event_by_round(round_number)
    except (ValueError, KeyError, AttributeError):
        event = None

    if event is None:
        return {
            "fp1_done": False,
            "fp2_done": False,
            "fp3_done": False,
            "sprint_quali_done": None,
            "sprint_race_done": None,
            "qualifying_done": False,
            "race_done": False,
            "previous_race_done": False,
            "is_sprint_weekend": False,
        }

    event_format = getattr(event, "EventFormat", "conventional") or "conventional"
    is_sprint = event_format in ("sprint", "sprint_shootout", "sprint_qualifying")

    def _session_done(identifier: str) -> bool:
        try:
            session_date = event.get_session_date(identifier, utc=True)
            if session_date is None:
                return False
            if session_date.tzinfo is None:
                session_date = session_date.replace(tzinfo=timezone.utc)
            # Session "done" if now is past session start + 2 hours
            return now > session_date + buffer
        except (ValueError, KeyError, AttributeError):
            return False

    fp1_done = _session_done("FP1") or _session_done("Practice 1")
    fp2_done = _session_done("FP2") or _session_done("Practice 2")
    fp3_done = _session_done("FP3") or _session_done("Practice 3")
    qualifying_done = _session_done("Q") or _session_done("Qualifying")
    race_done = _session_done("R") or _session_done("Race")

    sprint_quali_done = None
    sprint_race_done = None
    if is_sprint:
        sprint_quali_done = _session_done("SQ") or _session_done("Sprint Qualifying") or _session_done("Sprint Shootout")
        sprint_race_done = _session_done("S") or _session_done("Sprint")

    # Previous race done: round N-1 race result available
    previous_race_done = False
    if round_number > 1:
        try:
            prev_event = schedule.get_event_by_round(round_number - 1)
            if prev_event:
                prev_race_date = prev_event.get_session_date("R", utc=True)
                if prev_race_date and prev_race_date.tzinfo is None:
                    prev_race_date = prev_race_date.replace(tzinfo=timezone.utc)
                if prev_race_date:
                    previous_race_done = now > prev_race_date + buffer
        except (ValueError, KeyError, AttributeError):
            pass

    return {
        "fp1_done": fp1_done,
        "fp2_done": fp2_done,
        "fp3_done": fp3_done,
        "sprint_quali_done": sprint_quali_done,
        "sprint_race_done": sprint_race_done,
        "qualifying_done": qualifying_done,
        "race_done": race_done,
        "previous_race_done": previous_race_done,
        "is_sprint_weekend": is_sprint,
    }


def get_circuit_info(round_number: int, schedule: Any) -> Dict[str, Any]:
    """
    Fetch circuit metadata from FastF1 event schedule.
    Returns: circuit_name, circuit_id, country, is_street_circuit,
             lap_count, circuit_length_km.
    """
    result = {
        "circuit_name": "",
        "circuit_id": "",
        "country": "",
        "is_street_circuit": False,
        "lap_count": None,
        "circuit_length_km": None,
    }

    try:
        event = schedule.get_event_by_round(round_number)
    except (ValueError, KeyError, AttributeError):
        return result

    if event is None:
        return result

    result["circuit_name"] = getattr(event, "Location", "") or getattr(event, "EventName", "") or ""
    result["country"] = getattr(event, "Country", "") or ""
    result["circuit_id"] = getattr(event, "Location", "") or ""

    # Circuit ID - FastF1 Event may use Location as identifier
    loc_lower = str(result["circuit_name"]).lower().replace(" ", "_")
    result["circuit_id"] = loc_lower

    # Street circuit: check against known list
    check_str = f"{result['circuit_id']} {result['country']}".lower()
    for street in config.STREET_CIRCUITS:
        if street in check_str:
            result["is_street_circuit"] = True
            break

    # lap_count and circuit_length_km - FastF1 Event doesn't always have these
    # They may require loading a session; leave as None for now
    result["lap_count"] = getattr(event, "total_laps", None)
    result["circuit_length_km"] = getattr(event, "circuit_length", None)

    return result
