"""Predict GP/Sprint qualifying or races using only data available beforehand.
Run: python predict_anytime.py --race Singapore --session race
Requires the existing requirements.txt. No OpenAI API or LLM is used.
Uses a new training pipeline; it does not reproduce the original GitHub model.

SETUP: Keep session_influence.py, circuit_sections.py, grid_sources.py, openf1_data.py,
forecast_validation.py, tracks.csv and
requirements.txt beside this file. See START_HERE.txt for setup and scoring.
Select --session race, qualifying, sprint or sprint-qualifying. Rerun the same
command after another session's data becomes available. This predicts an
unstarted session, not an in-progress race. The first four weekends can use
an explicitly labelled evidence-only fallback; the trained model needs four
usable earlier weekends. Missing sessions are reported
and omitted; missing driver values are not filled with invented positions.

TRAINING: Qualifying and Sprint Qualifying share one family; Race and Sprint
share another. Explicit source weights distinguish formats. Each rerun trains
with the current availability mask: preweekend predictions use earlier form
alone, while later runs can use practice/qualifying already completed. Old
weekends are tested chronologically, with no future labels used for features.
Pooling Sprint and normal sessions is a practical small-data assumption, not
evidence they are identical. Recent form covers four previous weekends. The
base score combines 85% explicit session/history evidence with a 15% monotonic
native XGBoost adjustment. SQ after FP1 has a dedicated model. Normal qualifying
after FP3, Sprint after FP1/SQ and GP race after FP1/Sprint/Q can reorder the base front
runners using separate specialists; see START_HERE.txt for scope and saved-model formulas.
Backtests are small and probabilities uncalibrated.

TRACKS: Optional numeric geometry descriptors remain supported. tracks.csv also
supports manual overlapping straight/corner/braking/traction/tyre groups
and profile_source. Keep circuit_sections.py beside this script. Completed
sessions supply results for manual category matching. Straights, corners,
braking, traction and tyre demands can overlap. Category weights are manual
starting assumptions. Section telemetry is not downloaded or calculated in
normal runs and all section-pace columns remain excluded from model fitting.

WEATHER/UPGRADES: Observed weather comes from completed sessions, not forecasts.
--air-temp and --wet record observations/scenarios only; weather is not an
active model input in this version. There is no upgrade-news feed or quantified
upgrade effect. Recent team results can reflect changes without identifying them.

ROSTER/GRID: Dated FIA entry lists confirm entrants before the cutoff. A complete
later competitive session can supersede an older list; FP1 reserves stay separate.
--roster overrides automatic entries. Without verified entries, the existing
competitive/practice assumptions remain explicit. After qualifying, automatic
grid selection prefers dated FIA documents, then F1/OpenF1 records observed
before the cutoff. Qualifying order is the fallback. --grid overrides sources;
--grid-source qualifying explicitly uses qualifying order. Pit-lane starters
are identified separately and share a back-of-field score; delay is not modelled.

OUTPUTS: ~/F1Data/outputs/year_round_session/latest holds predictions, training,
prediction_inputs, backtest CSVs, model.json, run_info.json and section diagnostic
CSVs. Tables use mean simulated position. Race/Sprint show close adjacent
matchups on the lower driver's row; Q/SQ show pole share. Full simulation
diagnostics stay in simulation_details.csv. Backtest comparisons against grid
and qualifying order (history only for Q/SQ) use matching eligible weekends.
model.json stores the learned component; influence_policy.json records
the blend. Rerunning the same event/session replaces its latest files. Raw caches
are retained. --refresh explicitly renews data; --offline uses cached data only.
--rebuild-summaries recalculates summaries using ordinary raw cache reuse.
--as-of allows historical replay, but uses today's published historical
revisions, not original archived data snapshots.

VALIDATION: See START_HERE.txt for chronological comparisons, regression
checks and the Sprint Qualifying limitation. Cached replays do not validate
fresh timing downloads or the raw-lap cause of extreme legacy practice gaps.
Section pace remains disabled and excluded from training and predictions.
"""
from __future__ import annotations
import argparse
import json
import hashlib
import logging
import re
from collections import OrderedDict
from contextvars import ContextVar
from functools import wraps
from pathlib import Path
import numpy as np
import pandas as pd
import session_influence as influence
import grid_sources
import openf1_data
import forecast_validation
from circuit_sections import (GROUP_COLUMNS, GROUP_WEIGHTS, circuit_group_match,
                              historical_section_features)

ROOT = Path(__file__).resolve().parent
DATA_ROOT = Path.home() / "F1Data"
CACHE_ROOT = DATA_ROOT / "cache"
OUTPUT_ROOT = DATA_ROOT / "outputs"
SUMMARY_SCHEMA = 6
BACKTEST_WEEKENDS = 8
UNCERTAINTY_WEEKENDS = 4
CLOSE_CALL_MIN_PCT = 45.0
CLOSE_CALL_MAX_PCT = 55.0
EARLY_SEASON_SIGMA = 0.20  # Explicit uncalibrated assumption, not measured error.
SESSION_NAMES = {"Practice 1": "FP1", "Practice 2": "FP2", "Practice 3": "FP3",
                 "Sprint Qualifying": "SQ", "Sprint Shootout": "SQ",
                 "Sprint": "S", "Qualifying": "Q", "Race": "R"}
MODES = {"race": "R", "qualifying": "Q", "sprint": "S", "sprint-qualifying": "SQ"}
RACE_TYPES = {"R", "S"}
INPUTS = ("FP1", "FP2", "FP3", "SQ", "S", "Q")
TRACK_SCALES = {"grid_stickiness": 1.0, "length_km": 7.0,
                "longest_straight_km": 2.5, "slow_corner_fraction": 1.0,
                "high_speed_fraction": 1.0, "street": 1.0}


def number(value):
    try:
        value = float(value)
        return value if np.isfinite(value) else np.nan
    except (TypeError, ValueError):
        return np.nan


def mean_recent(values):
    values = [number(v) for v in values[-8:] if np.isfinite(number(v))]
    if not values:
        return np.nan
    result = values[0]
    for value in values[1:]:
        result = 0.45 * value + 0.55 * result
    return float(result)


def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return None
    if isinstance(value, np.generic):
        return value.item()
    return value


def session_schedule(event):
    result = []
    for index in range(1, 6):
        code = SESSION_NAMES.get(str(event.get(f"Session{index}", "")))
        if code:
            start = pd.to_datetime(event.get(f"Session{index}DateUtc"), utc=True, errors="coerce")
            result.append((code, start))
    return result


def allowed_before(event, target):
    codes = [code for code, _ in session_schedule(event)]
    if target not in codes:
        return []
    return [code for code in codes[:codes.index(target)] if code in INPUTS]


def select_event(schedule, name):
    if name.isdigit():
        matches = schedule[schedule.RoundNumber == int(name)]
    else:
        exact = pd.Series(False, index=schedule.index)
        partial = exact.copy()
        for col in ("EventName", "Location", "Country"):
            if col in schedule:
                text = schedule[col].astype(str).str.casefold()
                exact |= text == name.casefold()
                partial |= text.str.contains(name.casefold(), regex=False)
        matches = schedule[exact if exact.any() else partial]
    if len(matches) != 1:
        raise ValueError("Race name missing or ambiguous. Use --list-races and choose its round number.")
    return matches.iloc[0].to_dict()


def read_tracks(path):
    if not path.exists():
        print("No tracks.csv: circuit descriptors will be missing. Predictions use performance data.")
        return {}
    frame = pd.read_csv(
        path, encoding="utf-8-sig", sep=None, engine="python"
    )
    if "location" not in frame or frame.location.isna().any() or frame.location.duplicated().any():
        raise ValueError("tracks.csv needs one unique, nonblank location per row.")
    result = {}
    for row in frame.to_dict("records"):
        values = {key: number(row.get(key)) for key in TRACK_SCALES}
        for key in ("grid_stickiness", "slow_corner_fraction", "high_speed_fraction", "street"):
            if np.isfinite(values[key]) and not 0 <= values[key] <= 1:
                raise ValueError(f"{row['location']}: {key} must be between 0 and 1.")
        for key in ("length_km", "longest_straight_km"):
            if np.isfinite(values[key]) and values[key] <= 0:
                raise ValueError(f"{row['location']}: {key} must be positive.")
        for key in GROUP_COLUMNS + ("profile_source", "profile_basis"):
            value = row.get(key)
            values[key] = "" if pd.isna(value) else str(value).strip()
        result[str(row["location"])] = values
    return result

PACE_COMPOUNDS = ("SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET")


def tyre_pace_summary(laps, code, *, short_max_age=5):
    """Matched-tyre gaps and net stint trends, not fuel correction."""
    required = {"Driver", "Compound", "TyreLife", "FreshTyre",
                "LapNumber", "Stint", "LapStartTime", "lap_seconds"}
    if laps.empty or not required.issubset(laps.columns):
        return {}

    data = laps.copy()
    data["Compound"] = data.Compound.astype("string").str.upper()

    for column in ("TyreLife", "LapNumber", "Stint", "lap_seconds"):
        data[column] = pd.to_numeric(data[column], errors="coerce")

    data["start_s"] = pd.to_timedelta(
        data.LapStartTime, errors="coerce"
    ).dt.total_seconds()

    data = data[
        data.Compound.isin(PACE_COMPOUNDS)
        & data.FreshTyre.isin([True, False])
        & np.isfinite(data.TyreLife) & (data.TyreLife >= 1)
        & np.isfinite(data.LapNumber) & np.isfinite(data.Stint)
        & np.isfinite(data.start_s)
        & np.isfinite(data.lap_seconds) & (data.lap_seconds > 0)
    ].copy()

    if data.empty:
        return {}

    personal_best = data.groupby(["Driver", "Compound"], observed=True).lap_seconds.transform("min")
    data = data[data.lap_seconds <= personal_best * influence.PACE_MAX_LAP_SPREAD].copy()
    if data.empty:
        return {}

    data["age_band"] = ((data.TyreLife - 1) // 3).astype(int)

    # Practice: ten-minute windows. Race/Sprint: five-lap windows.
    data["phase"] = (
        (data.LapNumber - 1) // 5 if code in {"S", "R"}
        else data.start_s // 600
    ).astype(int)

    output = {}
    keys = ["Compound", "FreshTyre", "age_band", "phase"]

    def compare(frame, label, statistic, minimum):
        if frame.empty:
            return

        best = frame.groupby(keys + ["Driver"], observed=True).agg(
            pace=("lap_seconds", statistic),
            samples=("lap_seconds", "size")
        ).reset_index()

        best = best[best.samples >= minimum].copy()
        groups = best.groupby(keys, observed=True).pace
        best["peers"] = groups.transform("size")
        best["reference"] = groups.transform("min")
        best["spread"] = groups.transform("max") / best.reference
        best = best[(best.peers >= 2) & (best.spread <= influence.PACE_MAX_LAP_SPREAD)].copy()
        best["gap"] = 100 * (best.pace / best.reference - 1)

        for (driver, compound), group in best.groupby(
            ["Driver", "Compound"], observed=True
        ):
            row = output.setdefault(str(driver), {})
            row[f"{label}_{compound.lower()}_gap_pct"] = float(
                group.gap.median()
            )
            row[f"{label}_{compound.lower()}_matched_laps"] = int(group.samples.sum())
            row[label + "_matched_laps"] = (
                row.get(label + "_matched_laps", 0)
                + int(group.samples.sum())
            )

    if code.startswith("FP"):
        compare(data if short_max_age is None else data[data.TyreLife <= short_max_age], "short", "min", 1)

    if not (code.startswith("FP") or code in {"S", "R"}):
        return output

    running = (
        data[data.LapNumber > 1].copy()
        if code in {"S", "R"} else data
    )
    sustained = []
    trends = {}

    for _, stint in running.groupby(
        ["Driver", "Stint", "Compound", "FreshTyre"], observed=True
    ):
        stint = stint.sort_values("LapNumber")
        breaks = (
            stint.LapNumber.diff().ne(1)
            | stint.TyreLife.diff().ne(1)
            | (stint.start_s.diff() <= 0)
        ).cumsum()

        for _, run in stint.groupby(breaks):
            if len(run) < 4:
                continue

            sustained.append(run)
            slope = np.polyfit(run.TyreLife, run.lap_seconds, 1)[0]
            trends.setdefault(str(run.Driver.iloc[0]), []).append(
                float(100 * slope / run.lap_seconds.median())
            )

    if sustained:
        compare(pd.concat(sustained), "long", "median", 2)

    for driver, slopes in trends.items():
        output.setdefault(driver, {})[
            "long_trend_pct_per_lap"
        ] = float(np.median(slopes))

    return output


def sprint_qualifying_pace_summary(laps, code):
    """Keep the ordinary summary; add all-age FP1 comparisons only for SQ runs."""
    baseline = tyre_pace_summary(laps, code)
    if code != 'FP1':
        return baseline
    expanded = tyre_pace_summary(laps, code, short_max_age=None)
    for driver, values in expanded.items():
        baseline.setdefault(driver, {}).update({
            'sq_' + key: value for key, value in values.items() if key.startswith('short_')})
    return baseline


def race_session_context(results, raw_laps):
    """Finishing gap, completion and neutralisation context."""
    output = {}
    winners = results[results.Position.eq(1)]
    if winners.empty:
        return output

    winner = winners.iloc[0]
    winner_time = pd.to_timedelta(winner.get("Time"), errors="coerce")
    winner_seconds = (
        winner_time.total_seconds()
        if pd.notna(winner_time) else np.nan
    )
    winner_laps = pd.to_numeric(winner.get("Laps"), errors="coerce")
    n = len(results)

    for record in results.to_dict("records"):
        driver = record["Abbreviation"]
        status_value = record.get("Status")
        status = (
            "" if pd.isna(status_value)
            else str(status_value).strip().casefold()
        )
        laps = pd.to_numeric(record.get("Laps"), errors="coerce")
        grid = pd.to_numeric(record.get("GridPosition"), errors="coerce")
        position = pd.to_numeric(record.get("Position"), errors="coerce")

        finished = (
            float(
                status == "finished"
                or (status.startswith("+") and "lap" in status)
            )
            if status else np.nan
        )

        duration = pd.to_timedelta(record.get("Time"), errors="coerce")
        seconds = (
            duration.total_seconds()
            if pd.notna(duration) else np.nan
        )

        valid_gap = (
            status == "finished"
            and np.isfinite(winner_seconds)
            and winner_seconds > 0
            and np.isfinite(seconds)
            and seconds >= winner_seconds
            and np.isfinite(laps)
            and np.isfinite(winner_laps)
            and laps == winner_laps
        )

        fraction = (
            laps / winner_laps
            if np.isfinite(laps) and np.isfinite(winner_laps)
            and winner_laps > 0 else np.nan
        )

        neutralized = np.nan
        if {"Driver", "TrackStatus"}.issubset(raw_laps.columns):
            statuses = raw_laps.loc[
                raw_laps.Driver.eq(driver), "TrackStatus"
            ].dropna().astype(str)
            if len(statuses):
                neutralized = float(
                    statuses.str.contains(r"[4567]", regex=True).mean()
                )

        output[driver] = {
            "finish_gap_pct": (
                100 * (seconds - winner_seconds) / winner_seconds
                if valid_gap else np.nan
            ),
            "laps_completed_fraction": float(fraction),
            "finished": finished,
            "grid_gain_norm": (
                float((grid - position) / max(1, n - 1))
                if np.isfinite(grid) and grid > 0
                and np.isfinite(position) else np.nan
            ),
            "neutralized_lap_fraction": neutralized,
        }

    return output

class Store(openf1_data.Store):
    def __init__(self, year, now, refresh=False, offline=False, rebuild_summaries=False):
        super().__init__(openf1_data.Client(CACHE_ROOT, offline, refresh), year, now, tyre_pace_summary, processed_cache=True, rebuild=rebuild_summaries)


def circuit_similarity(a, b):
    # Need at least two geometry descriptors; a grid assumption alone is not
    # evidence of similar straights/corners.
    keys = [k for k in TRACK_SCALES if k != "grid_stickiness"
            and np.isfinite(number(a.get(k))) and np.isfinite(number(b.get(k)))]
    if len(keys) < 2:
        return np.nan
    distance = np.mean([abs(number(a[k]) - number(b[k])) / TRACK_SCALES[k] for k in keys])
    return float(np.exp(-4 * distance))


def features(driver, target_code, event, history, inputs, tracks, *, sprint_qualifying=False, qualifying_front=False, sprint_specialist=False, race_specialist=False):
    code, team = driver["driver"], driver["team"]
    row = {"sprint_target": float(target_code in {"SQ", "S"}),
           "round": float(event["RoundNumber"])}
    circuit = tracks.get(event["Location"], {})
    row.update({"track_" + k: number(circuit.get(k)) for k in TRACK_SCALES})
    for label, family in (("qualifying", {"Q", "SQ"}), ("race", RACE_TYPES)):
        records = [r for r in history if r["session"] in family]
        individual = [r for r in records if r["driver"] == code]
        row[label + "_driver_form"], row[label + "_history_weekends"] = influence.historical_form(
            records, int(event["RoundNumber"]), driver=code)
        row[label + "_team_form"], row[label + "_team_history_weekends"] = influence.historical_form(
            records, int(event["RoundNumber"]), team=team)
        values = [number(r["position_norm"]) for r in individual[-8:]]
        row[label + "_consistency"] = float(np.std(values)) if len(values) >= 2 else np.nan
        weights, performances = [], []
        for prior in individual:
            similarity = circuit_similarity(circuit, tracks.get(prior["location"], {}))
            if np.isfinite(similarity):
                weights.append(similarity * 0.85 ** max(0, int(event["RoundNumber"]) - prior["round"]))
                performances.append(prior["position_norm"])
        row[label + "_similar_tracks"] = float(np.average(performances, weights=weights)) if weights else np.nan
    row["known_air_temp"] = row["known_track_temp"] = row["known_rain"] = np.nan
    grid_source = inputs.get("Q" if target_code == "R" else "SQ") if target_code in RACE_TYPES else None
    grid_driver = next((d for d in grid_source["drivers"] if d["driver"] == code), {}) if grid_source else {}
    row["start_grid_norm"] = number(grid_driver.get("position_norm"))
    row["qualifying_grid_norm"] = row["start_grid_norm"]
    for session_code in INPUTS:
        data = inputs.get(session_code)
        row[session_code + "_available"] = float(data is not None)
        participant = next(
            (d for d in data["drivers"] if d["driver"] == code), {}
        ) if data else {}

        for key in ("position_norm", "gap_pct", "laps"):
            row[session_code + "_" + key] = number(participant.get(key))

        if session_code.startswith("FP"):
            row[session_code + "_position_norm"] = np.nan

        if session_code.startswith("FP") or session_code == "S":
            # Raw fastest-lap gap stays in cache, but is not a pace input.
            row[session_code + "_gap_pct"] = np.nan

            labels = (
                ("short", "long")
                if session_code.startswith("FP") else ("long",)
            )

            for label in labels:
                for compound in PACE_COMPOUNDS:
                    key = f"{label}_{compound.lower()}_gap_pct"
                    row[session_code + "_" + key] = number(
                        participant.get(key)
                    )

                key = label + "_matched_laps"
                row[session_code + "_" + key] = number(
                    participant.get(key, 0)
                )

            row[session_code + "_long_trend_pct_per_lap"] = number(
                participant.get("long_trend_pct_per_lap")
            )

        if session_code == "S":
            for key in (
                "finish_gap_pct", "laps_completed_fraction", "finished",
                "grid_gain_norm", "neutralized_lap_fraction"
            ):
                row["S_" + key] = number(participant.get(key))
    # Iterate in actual scheduled order, not alphabetic order, for latest weather.
    for session_code, _ in session_schedule(event):
        if session_code in inputs:
            weather = inputs[session_code].get("weather", {})
            for field, key in (("AirTemp", "known_air_temp"), ("TrackTemp", "known_track_temp"), ("Rainfall", "known_rain")):
                if np.isfinite(number(weather.get(field))):
                    row[key] = number(weather[field])
    for label in ("qualifying", "race"):
        extra, _ = historical_section_features(
            code, label, int(event["RoundNumber"]),
            [r for r in history if int(r["round"]) >= int(event["RoundNumber"]) - influence.HISTORY_WEEKENDS], {},
            tracks, event["Location"], team=team
        )
        row.update(extra)
    practices = []
    for order, session_code in enumerate(("FP1", "FP2", "FP3"), 1):
        data = inputs.get(session_code)
        if data:
            score = influence.pace_score(code, data, ("long", "short") if target_code in RACE_TYPES else ("short",))
            practices.append((score, order))
    row["practice_evidence_score"] = influence.weighted_available(practices)
    if target_code in {"Q", "SQ"}:
        row.update(influence.qualifying_practice_context(code, inputs))
    sprint = inputs.get("S")
    row["sprint_evidence_score"] = np.nan
    if sprint:
        participant = next((d for d in sprint["drivers"] if d['driver'] == code), {})
        # An early retirement cannot establish race pace from finishing position.
        # Its observed longer-run pace can still be used when comparable.
        position = number(participant.get('position_norm'))
        if number(participant.get('finished')) == 0 or number(participant.get('laps_completed_fraction')) < .75:
            position = np.nan
        row["sprint_evidence_score"] = influence.weighted_available([
            (position, .8), (influence.pace_score(code, sprint, ('long',)), .2)])
    if sprint_qualifying:
        context = influence.sprint_qualifying_context(code, team, int(event['RoundNumber']), history, inputs)
        row.update(context)
        if target_code == 'SQ':
            row['practice_evidence_score'] = context['sq_fp1_score']
    row.update(influence.add_influence(row, target_code))
    if qualifying_front:
        row.update(influence.qualifying_pole_context(code, team, target_code,
            int(event['RoundNumber']), history, inputs, row))
    if sprint_specialist:
        row.update(influence.sprint_specialist_context(code, team, int(event['RoundNumber']), history, inputs))
        row.update(influence.sprint_specialist_inputs(row, target_code))
    if race_specialist:
        row.update(influence.race_specialist_context(code, team, int(event['RoundNumber']), history, inputs))
        row.update(influence.race_specialist_inputs(row, target_code))
    if target_code in RACE_TYPES:
        row.update(influence.recovery_context(code, inputs))
    return row


def add_history(history, data, rnd, location):
    if data and data["code"] in {"Q", "SQ", "R", "S"}:
        for driver in data["drivers"]:
            if np.isfinite(number(driver.get("position_norm"))):
                history.append({**driver, "round": rnd, "location": location, "session": data["code"]})


def training_rows(events, all_data, family, mask, tracks, *, sprint_qualifying=False, qualifying_front=False, sprint_specialist=False, race_specialist=False):
    history, rows = [], []
    for event in events:
        rnd = int(event["RoundNumber"])
        data = all_data.get(rnd, {})
        # History is updated only after all examples for this weekend are built.
        # Same-weekend information enters only through explicit session inputs.
        for code in ("SQ", "Q", "S", "R"):
            label = data.get(code)
            if code not in family or label is None:
                continue
            inputs = {c: data[c] for c in allowed_before(event, code) if c in mask and c in data}
            for driver in label["drivers"]:
                y = number(driver.get("position_norm"))
                if not np.isfinite(y):
                    continue
                row = features(driver, code, event, history, inputs, tracks, sprint_qualifying=sprint_qualifying,
                               qualifying_front=qualifying_front, sprint_specialist=sprint_specialist,
                               race_specialist=race_specialist)
                # Actual historical grids are pre-race information, but use them
                # only at a stage where the corresponding qualifying is available.
                grid = number(driver.get("grid"))
                # Reporting only: never mistake a qualifying fallback for an
                # independently recorded historical starting grid.
                row['benchmark_grid_position'] = (
                    grid if code in RACE_TYPES and ("Q" if code == "R" else "SQ") in inputs
                    and np.isfinite(grid) and grid == int(grid) and 1 <= grid <= len(label['drivers'])
                    else np.nan)
                if code in RACE_TYPES:
                    row['recovery_grid_known'] = float(np.isfinite(row['benchmark_grid_position']))
                if code in RACE_TYPES and ("Q" if code == "R" else "SQ") in inputs and grid > 0:
                    row["start_grid_norm"] = (grid - 1) / max(1, len(label["drivers"]) - 1)
                    row.update(influence.add_influence(row, code))
                if sprint_specialist:
                    row.update(influence.sprint_specialist_inputs(row, code))
                if race_specialist:
                    row.update(influence.race_specialist_inputs(row, code))
                rows.append({**row, "target_position": number(driver.get('reported_position', driver.get('position'))),
                             "target_roster_size": len(label['drivers']), "label": y, "event_round": rnd,
                             "target_session": code, "driver": driver["driver"]})
        for code, _ in session_schedule(event):
            add_history(history, data.get(code), rnd, event["Location"])
    return pd.DataFrame(rows), history


_FIT_CACHE = ContextVar('forecast_fit_cache', default=None)


def reuse_fits_for_run(function):
    """Bounded, command-local native training reuse; never persist this cache."""
    @wraps(function)
    def wrapped(*args, **kwargs):
        token = _FIT_CACHE.set(dict(models=OrderedDict(), hits=0, misses=0))
        try:
            return function(*args, **kwargs)
        finally:
            _FIT_CACHE.reset(token)
    return wrapped


def fit(frame, columns):
    import xgboost as xgb
    sq_model = columns == influence.SPRINT_QUALIFYING_MODEL_COLUMNS
    pole_model = columns == influence.POLE_MODEL_COLUMNS
    sprint_model = columns == influence.SPRINT_MODEL_COLUMNS
    race_score_model = columns == influence.RACE_SCORE_MODEL_COLUMNS
    race_long_model = columns == influence.RACE_LONG_MODEL_COLUMNS
    race_model = race_score_model or race_long_model
    learned_share = influence.SPRINT_QUALIFYING_LEARNED_SHARE if sq_model else influence.LEARNED_SHARE

    if pole_model:
        learned_share = influence.POLE_LEARNED_SHARE
    if sprint_model:
        learned_share = influence.SPRINT_LEARNED_SHARE
    if race_model:
        learned_share = (influence.RACE_SCORE_LEARNED_SHARE if race_score_model
                         else influence.RACE_LONG_LEARNED_SHARE)
    labels = frame.label.to_numpy(dtype=np.float32)
    if pole_model:
        if not np.isfinite(labels).all() or not ((labels >= 0) & (labels <= 1)).all():
            raise ValueError('Invalid historical labels for the auxiliary pole model.')
        labels = (labels != 0).astype(np.float32)
        if len(np.unique(labels)) < 2:
            raise ValueError('Insufficient original pole/non-pole labels for the auxiliary model.')

    weights = 2. ** (-(frame.event_round.max() - frame.event_round.to_numpy()) / 6.)
    # A Sprint weekend must not get twice the total training weight.
    weekend_counts = frame.groupby("event_round").label.transform("size").to_numpy()
    weights = weights / weekend_counts * np.median(weekend_counts)

    if sq_model:
        original = weights.copy()
        weights *= np.where(frame.target_session.to_numpy() == "SQ", influence.SPRINT_QUALIFYING_TRAINING_RATIO, 1.)
        for _, indices in frame.groupby("event_round", sort=False).indices.items():
            weights[indices] *= original[indices].sum() / weights[indices].sum()

    if pole_model:
        original = weights.copy()
        for _, indices in frame.groupby(['event_round', 'target_session'], sort=False).indices.items():
            positives = np.sum(labels[indices] == 0)
            if positives:
                weights[np.asarray(indices)[labels[indices] == 0]] *= max(1., np.sum(labels[indices] == 1) / positives)
        for _, indices in frame.groupby('event_round', sort=False).indices.items():
            weights[indices] *= original[indices].sum() / weights[indices].sum()

    values = frame[columns].to_numpy(dtype=np.float32)

    practice_model = columns == influence.QUALIFYING_PRACTICE_MODEL_COLUMNS
    context_columns = set(influence.QUALIFYING_PRACTICE_CONTEXT_COLUMNS) if practice_model else set()
    if sq_model:
        context_columns = {c for c in columns if c not in influence.MODEL_COLUMNS
                           and not c.endswith(('_score', '_gap'))}
    if pole_model:
        context_columns = {c for c in columns if c not in influence.POLE_BASE_COLUMNS
                           and not c.endswith(('_score', '_gap_norm'))}
    if sprint_model:
        context_columns = {c for c in columns if c not in influence.SPRINT_BASE_COLUMNS
                           and not c.endswith(('_score', '_gap'))}
    if race_model:
        context_columns = {c for c in columns if c not in influence.RACE_SPECIALIST_BASE_COLUMNS
                           and not c.endswith(('_score', '_gap'))}
    parameters = {
        "objective": "binary:logistic" if pole_model else "reg:squarederror",
        "max_depth": (4 if race_score_model else 2 if race_long_model else
                      3 if pole_model or sprint_model else influence.SPRINT_QUALIFYING_MAX_DEPTH if sq_model else
                      influence.QUALIFYING_PRACTICE_MAX_DEPTH if practice_model else 2),
        "monotone_constraints": tuple(0 if c in context_columns else 1 for c in columns),
        "eta": 0.04,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "lambda": 3.0,
        "nthread": 2,
        "verbosity": 0,
    }
    seeds = influence.SPRINT_TRAINING_SEEDS if sprint_model else (42,)
    cache = _FIT_CACHE.get()
    key = None
    if cache is not None:
        # Hash the actual training inputs, not a round number or mutable frame
        # identity. Row order, missing values, labels, weights and settings matter.
        digest = hashlib.sha256(json.dumps(dict(columns=list(columns), parameters=parameters,
            seeds=list(seeds), rounds=200), sort_keys=True).encode())
        for array in (values, labels, weights):
            digest.update(str((array.shape, array.dtype.str)).encode())
            digest.update(array.tobytes(order='C'))
        key = digest.hexdigest()
    if cache is not None and key in cache['models']:
        boosters = cache['models'][key]
        cache['models'].move_to_end(key)
        cache['hits'] += 1
    else:
        training = xgb.DMatrix(values, label=labels, weight=weights, feature_names=columns)
        boosters = [xgb.train(parameters | {"seed": seed}, training,
                              num_boost_round=200) for seed in seeds]
        if cache is not None:
            cache['models'][key] = boosters
            cache['misses'] += 1
            if len(cache['models']) > 32:
                cache['models'].popitem(last=False)

    class NativeModel:
        def predict(self, data):
            inputs = xgb.DMatrix(
                data[columns].to_numpy(dtype=np.float32),
                feature_names=columns,
            )
            predictions = [np.clip(booster.predict(inputs), 0., 1.)
                           for booster in boosters]
            learned = predictions[0] if len(predictions) == 1 else np.mean(predictions, axis=0)
            if pole_model:
                learned = (pd.Series(learned).rank(method='average').to_numpy()-1) / max(1, len(data)-1)
            anchor = ('pole_influence_anchor' if pole_model else
                      'sp_influence_anchor' if sprint_model else
                      'gp_influence_anchor' if race_model else 'influence_anchor')
            return ((1 - learned_share) * data[anchor].to_numpy()
                    + learned_share * learned)

        def save_model(self, path):
            if len(boosters) == 1:
                boosters[0].save_model(str(path))
            else:
                # Keep every fitted native member in the same hashed artifact.
                # Clip each member before averaging, then apply the usual anchor.
                Path(path).write_text(json.dumps(dict(
                    schema=1, model_type='native_xgboost_ensemble',
                    feature_names=list(columns), training_seeds=list(seeds),
                    aggregation='mean_of_clipped_predictions', clip=[0., 1.],
                    anchor_column='sp_influence_anchor', learned_share=learned_share,
                    members=[json.loads(booster.save_raw(raw_format='json'))
                             for booster in boosters])), encoding='utf-8')

    return NativeModel()


def ranking_metrics(drivers, predicted, actual):
    """Compare scores with published integer positions, preserving gaps."""
    drivers = np.asarray(drivers)
    predicted, actual = np.asarray(predicted, dtype=float), np.asarray(actual, dtype=float)
    if len(drivers) < 3 or not (len(predicted) == len(actual) == len(drivers)):
        raise ValueError('Ranking comparison needs at least three matching drivers.')
    if not np.isfinite(predicted).all() or not np.isfinite(actual).all():
        raise ValueError('Ranking comparison requires complete scores and classifications.')
    order = np.lexsort((drivers, predicted))
    ranks = np.empty(len(drivers), dtype=int); ranks[order] = np.arange(1, len(drivers)+1)
    return forecast_validation.outcome_metrics(drivers.tolist(), ranks.tolist(), drivers.tolist(), actual.tolist())


def benchmark_records(group, predicted, rnd, target):
    """Reporting uses pre-target evidence; never fill a missing baseline with labels."""
    methods = {'Model': np.asarray(predicted, dtype=float)}
    if target in RACE_TYPES:
        methods.update({'Starting grid': group.get('benchmark_grid_position'),
                        'Qualifying order': group.get('qualifying_grid_norm')})
    else:
        # Q/SQ's own eventual order cannot be a pre-session benchmark.
        methods['History only'] = group.get('influence_history')
    records = []
    for method, values in methods.items():
        record = dict(round=int(rnd), session=target, method=method, eligible=False,
                      reason='', drivers=len(group), pick=None, actual=None, correct=None,
                      mean_rank_error=None, top3_hits=None)
        if len(group) < 3:
            record['reason'] = 'fewer than three classified drivers for a top-three comparison'
        elif values is None or not np.isfinite(np.asarray(values, dtype=float)).all():
            record['reason'] = 'missing pre-session evidence for one or more classified drivers'
        elif method == 'Starting grid' and (np.any(np.asarray(values) < 1)
                or len(set(values)) != len(values)):
            record['reason'] = 'missing/ambiguous grid slots; no qualifying fallback used'
        elif method == 'Qualifying order' and (np.any(np.asarray(values) < 0)
                or np.any(np.asarray(values) > 1)):
            record['reason'] = 'invalid qualifying positions'
        else:
            metrics = published_metrics(group, values)
            record.update(metrics, eligible=metrics['ranking_eligible'])
        records.append(record)
    return records


def published_metrics(group, scores):
    """Historical metadata is reporting-only and never enters a fit.

    Legacy caller frames without source metadata are scoreable only if their
    normalized labels establish a complete evenly spaced classification.
    """
    n = len(group)
    if 'target_roster_size' in group and group.target_roster_size.nunique() == 1:
        n = int(group.target_roster_size.iloc[0])
        positions = group.target_position.to_numpy(float)
    else:
        positions = group.label.to_numpy(float) * max(1, n-1) + 1
        if not np.allclose(np.sort(positions), np.arange(1, n+1), atol=1e-8):
            return dict(pick=str(group.driver.iloc[np.lexsort((group.driver.to_numpy(), scores))[0]]),
                        actual=None, correct=None, mean_rank_error=None, top3_hits=None,
                        winner_eligible=False, top3_eligible=False, ranking_eligible=False,
                        reason='Original classification metadata unavailable; not renumbering legacy partial labels.')
        positions = np.rint(positions)
    order = np.lexsort((group.driver.to_numpy(), np.asarray(scores)))
    ranks = np.empty(len(group), dtype=int); ranks[order] = np.arange(1, len(group)+1)
    known = np.isfinite(positions)
    return forecast_validation.outcome_metrics(group.driver.tolist(), ranks.tolist(),
                                               group.driver.to_numpy()[known].tolist(), positions[known].tolist(), n)


def comparison_summary(records, target):
    methods = ['Model', 'Starting grid', 'Qualifying order'] if target in RACE_TYPES else ['Model', 'History only']
    eligible = [{r['round'] for r in records if r['method'] == method and r['eligible']} for method in methods]
    common = set.intersection(*eligible)
    rows = []
    for method in methods:
        selected = [r for r in records if r['round'] in common and r['method'] == method and r['eligible']]
        if selected:
            rows.append({'Method': method, 'First correct': f"{sum(r['correct'] for r in selected)}/{len(selected)}",
                         'Podium drivers' if target in RACE_TYPES else 'Top-three drivers':
                             f"{sum(r['top3_hits'] for r in selected)}/{3*len(selected)}",
                         'Avg places out': float(np.mean([r['mean_rank_error'] for r in selected]))})
    return sorted(common), rows


def metric_comparison_summary(records, target):
    """Match methods separately for winner, podium and full-field metrics."""
    methods = ['Model', 'Starting grid', 'Qualifying order'] if target in RACE_TYPES else ['Model', 'History only']
    metrics = {'winner': ('winner_eligible', 'correct'),
               'podium': ('top3_eligible', 'top3_hits'),
               'ranking': ('ranking_eligible', 'mean_rank_error')}
    common = {}
    for metric, (flag, value) in metrics.items():
        available = [{r['round'] for r in records if r['method'] == method
                      and r.get(flag, r.get('eligible', False))
                      and r.get(value) is not None and np.isfinite(float(r[value]))}
                     for method in methods]
        common[metric] = sorted(set.intersection(*available))
    if not any(common.values()):
        return common, []
    table = []
    for method in methods:
        row = {'Method': method}
        selected = {r['round']: r for r in records if r['method'] == method}
        wins = [selected[r]['correct'] for r in common['winner']]
        podiums = [selected[r]['top3_hits'] for r in common['podium']]
        errors = [selected[r]['mean_rank_error'] for r in common['ranking']]
        row.update({'First correct': f"{sum(wins)}/{len(wins)}" if wins else 'unavailable',
                    'Podium drivers' if target in RACE_TYPES else 'Top-three drivers':
                        f"{sum(podiums)}/{3*len(podiums)}" if podiums else 'unavailable',
                    'Avg places out': float(np.mean(errors)) if errors else 'unavailable',
                    'Complete fields': len(errors)})
        table.append(row)
    return common, table


def train_and_check(frame, target_code, comparison_rows=None, qualifying_practice=False, sprint_qualifying=False, qualifying_front=False, sprint_specialist=False, race_specialist=False):
    # Keep the legacy columns for Race/Sprint and competitively anchored Q.
    # Practice-only GP Q additionally uses admitted per-session evidence/support.
    # Weather, raw lap times and section fields remain excluded from every fit.
    columns = list(influence.RACE_MODEL_COLUMNS if target_code in RACE_TYPES else
                   influence.SPRINT_QUALIFYING_MODEL_COLUMNS if target_code == 'SQ' and sprint_qualifying else
                   influence.QUALIFYING_PRACTICE_MODEL_COLUMNS if target_code == 'Q' and qualifying_practice
                   else influence.MODEL_COLUMNS)
    rounds = sorted(frame.event_round.unique())
    if len(rounds) < 4:
        raise ValueError("Need usable history from at least four earlier weekends in this season.")
    test_rounds = [
        rnd for rnd in rounds[3:]
        if (
            (frame.event_round == rnd)
            & (frame.target_session == target_code)
        ).any()
    ][-BACKTEST_WEEKENDS:]

    if not test_rounds:
        raise ValueError(
            f"No usable {target_code} backtests with at least "
            "three earlier training weekends."
        )

    errors, details, comparisons, probability_records = [], [], [], []
    for rnd in test_rounds:
        train = frame[frame.event_round < rnd]
        test = frame[
            (frame.event_round == rnd)
            & (frame.target_session == target_code)
        ]
        model = fit(train, columns)
        predicted = model.predict(test[columns])
        for session_code in test.target_session.unique():
            loc = np.where(test.target_session.to_numpy() == session_code)[0]
            group = test.iloc[loc]
            base_guess = predicted[loc]
            guess = base_guess
            errors.extend([{"session": session_code, "round": rnd, "error": float(e)}
                           for e in group.label.to_numpy() - base_guess])
            if (qualifying_front and target_code == 'Q' and group.FP3_available.eq(1).any()
                    and (train.label.eq(0).any() and train.label.ne(0).any())):
                pole = fit(train, influence.POLE_MODEL_COLUMNS)
                guess = influence.reorder_qualifying_front(base_guess,
                    pole.predict(group[influence.POLE_MODEL_COLUMNS]), group.driver.to_numpy())
            if (sprint_specialist and target_code == 'S'
                    and group.FP1_available.eq(1).any() and group.SQ_available.eq(1).any()):
                specialist = fit(train, influence.SPRINT_MODEL_COLUMNS)
                guess = influence.reorder_sprint_front(base_guess,
                    specialist.predict(group[influence.SPRINT_MODEL_COLUMNS]), group.driver.to_numpy())
            if (race_specialist and target_code == 'R'
                    and group.FP1_available.eq(1).any() and group.S_available.eq(1).any()
                    and group.Q_available.eq(1).any()):
                race_score = fit(train, influence.RACE_SCORE_MODEL_COLUMNS)
                race_long = fit(train, influence.RACE_LONG_MODEL_COLUMNS)
                vote = influence.race_specialist_ranks(
                    race_score.predict(group[influence.RACE_SCORE_MODEL_COLUMNS]),
                    race_long.predict(group[influence.RACE_LONG_MODEL_COLUMNS]))
                guess = influence.reorder_race_front(base_guess, vote, group.driver.to_numpy())
            guess = influence.recovery_scores(guess, group.to_dict('records'), target_code)
            if target_code in {'R', 'Q'}:
                probability_records.append(dict(round=int(rnd), scores=guess.tolist(),
                    actual=group.get('target_position', pd.Series(np.nan, index=group.index)).to_numpy(dtype=float).tolist(),
                    roster_sizes=group.get('target_roster_size', pd.Series(np.nan, index=group.index)).to_numpy(dtype=float).tolist()))
            details.append({"round": int(rnd), "session": session_code,
                            **published_metrics(group, guess)})
            comparisons.extend(benchmark_records(group, guess, rnd, session_code))
    uncertainty_rounds = set(test_rounds[-UNCERTAINTY_WEEKENDS:])
    recent_errors = [r for r in errors if r['round'] in uncertainty_rounds]
    exact = [r["error"] for r in recent_errors if r["session"] == target_code]
    residuals = exact if len(exact) >= 20 else [r["error"] for r in recent_errors]
    if len(residuals) < 2:
        raise ValueError("Insufficient earlier test errors to estimate uncertainty.")
    winners = [d for d in details if d['winner_eligible']]
    podiums = [d for d in details if d['top3_eligible']]
    fields = [d for d in details if d['ranking_eligible']]
    print(f"Backtest: {sum(d['correct'] for d in winners)}/{len(winners)} first-place picks; "
          f"{len(details)} candidate tests of the requested session type.")
    error_text = f"{np.mean([d['mean_rank_error'] for d in fields]):.2f}" if fields else 'unavailable'
    print(f"Backtest ranking: mean position error {error_text} ({len(fields)} complete fields); "
          f"top-three drivers found {sum(d['top3_hits'] for d in podiums)}/{3*len(podiums)}.")
    if len(fields) < len(details):
        print('Incomplete results: metrics use separate eligible counts; original positions and exclusions are recorded in backtest.csv.')
    common, table = metric_comparison_summary(comparisons, target_code)
    if table:
        print("Backtest comparison: matching weekends per metric; counts shown below; lower places out is better.")
        print(pd.DataFrame(table).to_string(index=False, float_format=lambda x: f'{x:.2f}'))
    else:
        print('Backtest comparison unavailable: insufficient matching pre-session baseline evidence.')
    if any(len(rounds) < len(test_rounds) for rounds in common.values()):
        print('Missing comparisons are excluded from every method for that metric; reasons saved in backtest_comparisons.csv.')
    if comparison_rows is not None:
        comparison_rows.extend(comparisons)
    print(f"Simulation uncertainty uses the latest {len(uncertainty_rounds)} eligible tests; "
          f"the report shows up to {BACKTEST_WEEKENDS}.")
    if len(exact) < 20:
        print("Uncertainty uses pooled session-family errors; requested-session evidence is sparse.")
    if qualifying_front:
        print("Front correction backtests use the corrected scores; simulation spread retains base-model errors.")
    if sprint_specialist:
        print("Sprint correction backtests use the specialist order; simulation spread retains base-model errors.")
    if race_specialist:
        print("GP race correction backtests use the specialist order; simulation spread retains base-model errors.")
    if target_code in RACE_TYPES:
        print("Recovery backtests use bounded evidence adjustments; simulation spread retains base-model errors.")
    sigma = max(float(np.std(residuals, ddof=1)), 0.03)
    model = fit(frame, columns)
    model.probability_records = probability_records
    model.uncertainty_report = dict(basis='earlier base-model out-of-fold residual standard deviation',
        residual_rows=len(residuals), residual_weekends=len(uncertainty_rounds),
        residual_rounds=sorted(int(r) for r in uncertainty_rounds),
        requested_session_rows=len(exact), pooled=len(exact) < 20,
        labels='existing normalized finishing-order labels, including derived retirement orders',
        floor=.03, calibrated=False)
    return model, columns, sigma, details


def early_season_model(inputs):
    """Use existing evidence only; never fit or invent earlier-season labels."""
    scores = inputs['influence_anchor'].to_numpy(dtype=float)
    if len(scores) < 3 or not np.isfinite(scores).all() or np.ptp(scores) < 1e-9:
        raise ValueError('Not enough distinguishing evidence for an early-season forecast. '
                         'Wait for practice/qualifying or provide a verified roster if needed.')

    class EvidenceModel:
        uncertainty_report = dict(basis='fixed early-season assumption; no measured residuals',
            residual_rows=0, residual_weekends=0, residual_rounds=[],
            requested_session_rows=0, pooled=False, calibrated=False)
        def predict(self, data):
            return data['influence_anchor'].to_numpy(dtype=float)

        def save_model(self, path):
            Path(path).write_text(json.dumps(dict(model_type='early_season_evidence',
                trained=False, uncertainty_sigma=EARLY_SEASON_SIGMA,
                uncertainty_basis='uncalibrated fixed assumption; no measured backtest error')),
                encoding='utf-8')

    print('Early-season fallback: existing evidence score; no trained ML adjustment.')
    print('Backtests unavailable for this fallback; simulation spread uses an uncalibrated assumption.')
    return EvidenceModel(), ['influence_anchor'], EARLY_SEASON_SIGMA, []


def sprint_calibration_features(table, scores):
    columns = ['model_score', 'influence_history', 'influence_anchor',
               'influence_grid_qualifying', 'start_grid_norm', 'qualifying_grid_norm',
               'practice_evidence_score', 'race_driver_form', 'race_team_form',
               'sprint_target', 'gap_to_fastest', 'gap_to_next']
    out = table.copy()
    scores = np.asarray(scores, float)
    out['model_score'] = scores
    out['gap_to_fastest'] = 0.
    out['gap_to_next'] = 0.
    groups = (table.groupby(['event_round', 'target_session'], sort=False).indices.values()
              if 'event_round' in table else [np.arange(len(table))])
    for ids in groups:
        values = scores[ids]
        gaps = np.abs(values[:, None] - values[None, :])
        np.fill_diagonal(gaps, np.inf)
        out.iloc[ids, out.columns.get_loc('gap_to_fastest')] = values - values.min()
        out.iloc[ids, out.columns.get_loc('gap_to_next')] = gaps.min(axis=1) if len(ids) > 1 else 0.
    return out.reindex(columns=columns).to_numpy(float)


def sprint_calibration(frame, inputs, scores, sigma, target, early, target_round):
    """Locked Sprint-only residual GP; no target results or external research files."""
    policy = dict(active=False, reason='Sprint only; trained forecasts required',
                  calibrated=False, backtest_scope='base predictor; excludes this final calibration',
                  prior_rounds=[], kernel='rbf', length=.75, observation_noise=.5,
                  bias_limit=.15, residual_window=8, minimum_residual_weekends=3)
    if target != 'S' or early:
        return scores, None, policy, None
    if not (frame.event_round < target_round).all():
        raise ValueError('Sprint calibration requires strictly earlier training weekends.')
    records = []
    # Select the same final residual window before fitting discarded old folds.
    # Every retained fold still trains on its entire strictly earlier history.
    residual_rounds = set([rnd for rnd in sorted(frame.event_round.unique())
        if frame.loc[frame.event_round < rnd, 'event_round'].nunique() >= 3][-8:])
    for (rnd, code), group in frame.groupby(['event_round', 'target_session'], sort=False):
        if rnd not in residual_rounds:
            continue
        train = frame[frame.event_round < rnd]
        if train.event_round.nunique() < 3:
            continue
        guess = fit(train, influence.RACE_MODEL_COLUMNS).predict(group[influence.RACE_MODEL_COLUMNS])
        if code == 'S' and group.FP1_available.eq(1).any() and group.SQ_available.eq(1).any():
            specialist = fit(train, influence.SPRINT_MODEL_COLUMNS)
            guess = influence.reorder_sprint_front(guess,
                specialist.predict(group[influence.SPRINT_MODEL_COLUMNS]), group.driver.to_numpy())
        guess = influence.recovery_scores(guess, group.to_dict('records'), code)
        chunk = group.copy()
        chunk['corrected_error'] = group.label.to_numpy() - guess
        records.append(chunk)
    if not records:
        policy['reason'] = 'No earlier out-of-fold residual weekends'
        return scores, None, policy, None
    residual = pd.concat(records)
    rounds = sorted(residual.event_round.unique())[-8:]
    residual = residual[residual.event_round.isin(rounds)]
    policy['prior_rounds'] = [int(r) for r in rounds]
    policy['residual_rows'] = len(residual)
    if len(rounds) < 3:
        policy['reason'] = 'Fewer than three earlier residual weekends'
        return scores, None, policy, None
    xx = sprint_calibration_features(residual, residual.label.to_numpy() - residual.corrected_error.to_numpy())
    xs = sprint_calibration_features(inputs, scores)
    med = np.array([np.median(v[np.isfinite(v)]) if np.isfinite(v).any() else 0. for v in xx.T])
    missing, current_missing = ~np.isfinite(xx), ~np.isfinite(xs)
    xx, xs = np.where(missing, med, xx), np.where(current_missing, med, xs)
    scale = np.maximum(.1, np.std(xx, axis=0))
    xx, xs = np.c_[(xx-med)/scale, missing], np.c_[(xs-med)/scale, current_missing]
    def kernel(a, b):
        distance = np.maximum(0., (a*a).sum(axis=1)[:, None] + (b*b).sum(axis=1)[None, :] - 2*a@b.T)
        return sigma**2 * np.exp(-.5*distance/(.75**2*a.shape[1]))
    k = kernel(xx, xx)
    rnd = residual.event_round.to_numpy()
    k += .25*sigma**2*(rnd[:, None] == rnd[None, :])
    k += np.eye(len(k))*((.5*sigma)**2 + 1e-7)
    cross = kernel(xx, xs)
    factor = np.linalg.cholesky(k)
    def solve(value):
        return np.linalg.solve(factor.T, np.linalg.solve(factor, value))
    alpha = solve(residual.corrected_error.to_numpy())
    adjusted = scores + np.clip(cross.T@alpha, -.15, .15)
    covariance = kernel(xs, xs) - cross.T@solve(cross) + np.eye(len(scores))*(.5*sigma)**2
    eigenvalues, vectors = np.linalg.eigh(covariance)
    covariance = (vectors*np.maximum(.0009, eigenvalues))@vectors.T
    policy.update(active=True, reason='At least three strictly earlier residual weekends',
                  noise='joint Gaussian posterior score noise', parameter_selection='fixed historical research candidate; not tuned during prediction')
    state = dict(training_features=xx, current_features=xs, median=med, feature_scale=scale,
                 alpha=alpha, base_scores=np.asarray(scores), adjusted_scores=adjusted,
                 covariance=covariance, residual_rounds=rnd,
                 residual_errors=residual.corrected_error.to_numpy())
    return adjusted, covariance, policy, state


def rank_probability_basis(scores, kind):
    values = np.asarray(scores, dtype=float)
    if values.ndim != 1 or len(values) < 3 or not np.isfinite(values).all():
        raise ValueError('Rank probabilities require at least three finite driver scores.')
    if kind == 'score':
        return values - values.min()
    if kind == 'rank':
        return (pd.Series(values).rank(method='average').to_numpy()-1)/(len(values)-1)
    raise ValueError('Unknown rank probability basis.')


def rank_probability_policy(records, sigma, target, early, target_round, inputs):
    """Learn uncertainty from earlier complete-field, out-of-fold predictions.

    Actual published positions enter this likelihood only, never model features.
    Average plausible temperatures instead of selecting the sharpest fitted one.
    """
    policy = dict(active=False, method='stagewise Plackett-Luce posterior mixture',
        calibrated=False, minimum_prior_fields=3, prior_rounds=[], excluded=[],
        reason='only trained Race and final-stage GP qualifying are supported')
    if early or target not in {'R', 'Q'}:
        return policy
    if target == 'Q' and not any(
            key in inputs and inputs[key].eq(1).any()
            for key in ['FP3_available', 'S_available', 'SQ_available']):
        policy['reason'] = 'no admitted FP3 or Sprint/SQ evidence; existing uncertainty retained'
        return policy
    simulation_uncertainty(sigma, 1)
    valid = []
    seen = set()
    for record in records:
        rnd = int(record['round'])
        if rnd >= target_round or rnd in seen:
            raise ValueError('Probability history must contain unique, strictly earlier rounds.')
        seen.add(rnd)
        scores = np.asarray(record['scores'], float)
        actual = np.asarray(record['actual'], float)
        sizes = np.asarray(record['roster_sizes'], float)
        reason = None
        if (scores.ndim != 1 or len(scores) < 3 or not np.isfinite(scores).all()
                or actual.shape != scores.shape or sizes.shape != scores.shape
                or not np.all(sizes == len(scores))):
            reason = 'incomplete historical forecast field'
        else:
            known = actual[np.isfinite(actual)]
            if (len(known) != len(np.unique(known)) or np.any(known < 1)
                    or np.any(known > len(scores)) or np.any(known != np.floor(known))
                    or np.sum(actual == 1) != 1):
                reason = 'ambiguous or unavailable published positions'
        if reason:
            policy['excluded'].append(dict(round=rnd, reason=reason))
        else:
            valid.append(dict(round=rnd, scores=scores, actual=actual))
    valid = sorted(valid, key=lambda r: r['round'])[-BACKTEST_WEEKENDS:]
    policy['prior_rounds'] = [r['round'] for r in valid]
    if len(valid) < 3 or sum({1, 2, 3}.issubset(r['actual']) for r in valid) < 3:
        policy['reason'] = 'fewer than three earlier complete forecast fields with published podiums'
        return policy
    kind = 'score' if target == 'R' else 'rank'
    anchor = max(.01, float(sigma)*np.sqrt(6)/np.pi)
    lo, hi = max(-2.5, np.log(.01/anchor)), min(1.5, np.log(1/anchor))
    nodes, quadrature = np.polynomial.legendre.leggauss(33)
    theta = (nodes+1)*(hi-lo)/2+lo
    temperatures = anchor*np.exp(theta)
    penalties = np.zeros((2, len(theta)))
    last_round = valid[-1]['round']
    for record in valid:
        values = rank_probability_basis(record['scores'], kind)
        available = np.ones(len(values), bool)
        weight = 2**(-(last_round-record['round'])/6)
        for position in [1, 2, 3]:
            selected = np.flatnonzero(record['actual'] == position)
            if len(selected) != 1:
                break
            index = selected[0]
            logits = -values[available, None]/temperatures
            maximum = logits.max(axis=0)
            logsum = maximum+np.log(np.exp(logits-maximum).sum(axis=0))
            penalties[int(position > 1)] += weight*(logsum+values[index]/temperatures)
            available[index] = False
    logweights = np.log(quadrature)[None, :]-penalties-.25*theta[None, :]**2
    weights = np.exp(logweights-logweights.max(axis=1, keepdims=True))
    weights /= weights.sum(axis=1, keepdims=True)
    policy.update(active=True, reason='sufficient earlier published winner/podium evidence',
        basis=kind, temperatures=temperatures.tolist(), first_weights=weights[0].tolist(),
        podium_weights=weights[1].tolist(), tail=anchor, quadrature_nodes=33,
        log_temperature_prior_precision=.5, recency_half_life_rounds=6,
        likelihood='published first place, then conditional second/third; missing ranks stop likelihood',
        selection_caveat='retrospective inspected season; no guarantee of calibrated future chances')
    return policy


def rank_probability_moments(scores, policy):
    """Exact first/top-three marginals and expected ranks for the saved mixture."""
    values = rank_probability_basis(scores, policy['basis'])
    n = len(values)
    temperatures = np.asarray(policy['temperatures'], float)
    first_weights = np.asarray(policy['first_weights'], float)
    podium_weights = np.asarray(policy['podium_weights'], float)
    if (temperatures.ndim != 1 or not len(temperatures)
            or not np.isfinite(temperatures).all() or np.any(temperatures <= 0)
            or not np.isfinite(policy['tail']) or policy['tail'] <= 0):
        raise ValueError('Rank probability temperatures must be positive and finite.')
    for weights in [first_weights, podium_weights]:
        if (weights.shape != temperatures.shape or not np.isfinite(weights).all()
                or np.any(weights < 0) or not np.isclose(weights.sum(), 1., atol=1e-12, rtol=0)):
            raise ValueError('Rank probability mixture weights must sum to one.')
    def softmax(logits, axis):
        exp = np.exp(logits-logits.max(axis=axis, keepdims=True))
        return exp/exp.sum(axis=axis, keepdims=True)
    first = np.zeros(n)
    conditional = np.zeros((n, n, n))
    idx = np.arange(n)
    for temperature, w1, w23 in zip(temperatures, first_weights, podium_weights):
        logits = -values/temperature
        first += w1*softmax(logits, 0)
        second = np.broadcast_to(logits, (n, n)).copy()
        np.fill_diagonal(second, -np.inf)
        third = np.broadcast_to(logits, (n, n, n)).copy()
        third[idx, :, idx] = -np.inf
        third[:, idx, idx] = -np.inf
        conditional += w23*softmax(second, 1)[:, :, None]*softmax(third, 2)
    joint = first[:, None, None]*conditional
    pair12, pair13, pair23 = joint.sum(axis=2), joint.sum(axis=1), joint.sum(axis=0)
    second, third = pair12.sum(axis=0), pair13.sum(axis=0)
    top3 = first+second+third
    included = pair12+pair13+pair23
    included += included.T.copy()
    surviving = 1-top3[:, None]-top3[None, :]+included
    np.fill_diagonal(surviving, 0)
    tail_pair = 1/(1+np.exp(np.clip((values[None, :]-values[:, None])/policy['tail'], -700, 700)))
    average = first+2*second+3*third+4*(1-top3)+(surviving*tail_pair).sum(axis=1)
    return first, top3, average


def simulate_rank_probabilities(scores, count, policy, seed=42):
    """Draw coherent full orders; all displayed shares use these same draws."""
    simulation_uncertainty(0., count)
    _, _, average = rank_probability_moments(scores, policy)
    values = rank_probability_basis(scores, policy['basis'])
    rng = np.random.default_rng(seed)
    t1 = rng.choice(policy['temperatures'], count, p=policy['first_weights'])
    t23 = rng.choice(policy['temperatures'], count, p=policy['podium_weights'])
    n = len(values)
    rows = np.arange(count)
    # Negative Gumbel keys give Plackett-Luce choices favouring lower scores.
    first = np.argmin(values-rng.gumbel(size=(count, n))*t1[:, None], axis=1)
    middle = values-rng.gumbel(size=(count, n))*t23[:, None]
    middle[rows, first] = np.inf
    podium = np.argsort(middle, axis=1)[:, :2]
    tail = values-rng.gumbel(size=(count, n))*policy['tail']
    tail[rows, first] = np.inf
    np.put_along_axis(tail, podium, np.inf, axis=1)
    ranks = np.column_stack([first, podium, np.argsort(tail, axis=1)[:, :n-3]])
    win = np.bincount(first, minlength=n)*100/count
    top3 = np.bincount(ranks[:, :3].ravel(), minlength=n)*100/count
    positions = np.empty(ranks.shape, dtype=np.int32)
    np.put_along_axis(positions, ranks, np.arange(1, n+1)[None, :], axis=1)
    return win, top3, average, positions


def simulation_uncertainty(sigma, count, estimation=None, noise='normal'):
    """Sampling precision is not the error of the real-world prediction."""
    if (isinstance(count, (bool, np.bool_)) or not isinstance(count, (int, np.integer)) or count < 1
            or isinstance(sigma, (bool, np.bool_))
            or not isinstance(sigma, (int, float, np.integer, np.floating))
            or not np.isfinite(sigma) or sigma < 0):
        raise ValueError('Simulation requires a nonnegative finite spread and positive integer count.')
    if noise not in {'normal', 'gumbel'}:
        raise ValueError('Unknown simulation noise law.')
    return dict(noise='independent Gaussian score noise' if noise == 'normal' else 'independent Gumbel score noise',
        noise_law=noise, sigma=float(sigma), gumbel_scale=float(sigma*np.sqrt(6)/np.pi) if noise == 'gumbel' else None,
        mean_position_basis='analytic expectation under the same score-noise law; no Monte Carlo ordering jitter',
        simulations=int(count), seed=42, calibrated=False,
        estimation=estimation or dict(basis='caller-provided spread assumption', calibrated=False),
        maximum_share_sampling_standard_error_pp=float(50/np.sqrt(count)),
        sampling_error_scope='Monte Carlo precision of a share under this assumed model; not real-world forecast error',
        small_sample_warning=bool(count < 5000))


def expected_positions(scores, sigma, noise='normal'):
    """Exact expected ranks for supported iid noise; shares still use draws.

    E[rank_i] = 1 + sum(P(j finishes ahead of i)). Pair differences are
    Gaussian with SD sqrt(2)*sigma, or logistic with Gumbel scale beta.
    """
    from math import erf
    simulation_uncertainty(sigma, 1, noise=noise)
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 1 or not len(scores) or not np.isfinite(scores).all():
        raise ValueError('Simulation needs a nonempty one-dimensional array of finite scores.')
    difference = scores[:, None] - scores[None, :]
    if sigma == 0:
        # Degenerate internal scenario: use exactly the deterministic tie
        # ordering produced by the zero-noise draws, rather than a limit as
        # positive noise approaches zero.
        result = np.empty(len(scores), dtype=float)
        result[np.argsort(scores)] = np.arange(1, len(scores)+1)
        return result
    elif noise == 'normal':
        pair = .5 + .5*np.fromiter((erf(v) for v in (difference/(2*sigma)).ravel()),
                                   dtype=float, count=difference.size).reshape(difference.shape)
    else:
        beta = sigma*np.sqrt(6)/np.pi
        pair = 1/(1+np.exp(np.clip(-difference/beta, -700, 700)))
    return .5 + pair.sum(axis=1)  # remove self-comparison .5, add initial rank 1


def simulate(scores, sigma, count, return_positions=False, noise='normal', covariance=None):
    simulation_uncertainty(sigma, count, noise=noise)
    scores = np.asarray(scores, dtype=float)
    average = expected_positions(scores, sigma, noise)
    rng = np.random.default_rng(42)
    perturbations = (rng.normal(0, sigma, (count, len(scores))) if noise == 'normal' else
                     rng.gumbel(0, sigma*np.sqrt(6)/np.pi, (count, len(scores))))
    if covariance is not None:
        from math import erf
        covariance = np.asarray(covariance, float)
        if (noise != 'normal' or covariance.shape != (len(scores), len(scores))
                or not np.isfinite(covariance).all()
                or not np.allclose(covariance, covariance.T)):
            raise ValueError('Joint Gaussian simulation requires a finite symmetric covariance.')
        factor = np.linalg.cholesky(covariance)
        variance = np.diag(covariance)[:, None] + np.diag(covariance)[None, :] - 2*covariance
        difference = (scores[:, None]-scores[None, :])/np.sqrt(np.maximum(1e-12, variance))
        pair = .5 + .5*np.fromiter((erf(v/np.sqrt(2)) for v in difference.ravel()),
                                   float, count=difference.size).reshape(difference.shape)
        average = .5 + pair.sum(axis=1)
        perturbations = np.random.default_rng(42).normal(size=(count, len(scores)))@factor.T
    ranks = np.argsort(scores[None, :] + perturbations, axis=1)
    win = np.bincount(ranks[:, 0], minlength=len(scores)) * 100 / count
    top3 = np.bincount(ranks[:, :min(3, len(scores))].ravel(), minlength=len(scores)) * 100 / count
    result = (win, top3, average)
    if return_positions:
        positions = np.empty(ranks.shape, dtype=np.int32)
        np.put_along_axis(positions, ranks, np.arange(1, len(scores)+1)[None, :], axis=1)
        return (*result, positions)
    return result


def prediction_tables(drivers, scores, win, top3, average, positions, target):
    """Display by expected position; shares and close calls use the same draws."""
    names = np.asarray([d['driver'] for d in drivers])
    order = np.lexsort((names, scores, average))
    short_names = [str(d.get('name', d['driver'])).split()[-1] for d in drivers]
    labels = [str(d.get('name', d['driver'])) if short_names.count(short_names[i]) > 1 else short_names[i]
              for i, d in enumerate(drivers)]
    rows, audit = [], []
    for rank, i in enumerate(order, 1):
        participant = drivers[i]
        row = dict(predicted_position=rank, driver=participant['driver'],
                   name=participant.get('name', participant['driver']), team=participant['team'])
        above, ahead, close_call = None, None, ''
        if rank > 1:
            j = order[rank-2]
            above = drivers[j]['driver']
            ahead = float(np.mean(positions[:, i] < positions[:, j]) * 100)
            if CLOSE_CALL_MIN_PCT <= ahead <= CLOSE_CALL_MAX_PCT:
                close_call = f'↑ {labels[i]} beats {labels[j]} in {ahead:.1f}% of simulations'
        if target in RACE_TYPES:
            row.update(mean_position=float(average[i]), close_call=close_call)
        else:
            row['pole_pct'] = float(win[i])
        rows.append(row)
        audit.append(dict(predicted_position=rank, driver=participant['driver'], score=float(scores[i]),
                          first_pct=float(win[i]), top3_pct=float(top3[i]), mean_position=float(average[i]),
                          driver_above=above, ahead_of_above_pct=ahead,
                          close_call=bool(close_call) if target in RACE_TYPES else False))
    return pd.DataFrame(rows), pd.DataFrame(audit)


def print_prediction_table(output):
    display = output.drop(columns='driver').rename(columns={
        'predicted_position': 'Position', 'name': 'Driver', 'team': 'Team',
        'mean_position': 'Mean position', 'pole_pct': 'Pole share', 'close_call': 'Close call'})
    if 'Pole share' in display:
        display['Pole share'] = display['Pole share'].map(lambda x: f'{x:.1f}%')
    rendered = display.to_string(index=False, float_format=lambda x: f'{x:.2f}')
    # Older Windows terminals may not support Unicode; preserve the meaning.
    import sys
    encoding = getattr(sys.stdout, 'encoding', None) or 'utf-8'
    try:
        '↑'.encode(encoding)
    except UnicodeEncodeError:
        rendered = rendered.replace('↑', '^')
    print(rendered)


def prediction_roster(current, allowed, usable_events, all_data):
    """Avoid replacing competitive entrants with an FP1 reserve lineup.

    FP1 can contain reserve drivers. Prefer a competitive list, then a full
    FP2/FP3 list, otherwise assume the previous competitive entries unchanged.
    Practice lineups and carry-forward entries are assumptions: --roster can
    confirm substitutions. This only selects entrants, not pace evidence.
    """
    competitive = {"R", "Q", "S", "SQ"}
    codes = [code for code in allowed if code in current and code in competitive]
    if codes:
        code = codes[-1]
        return current[code]["drivers"], "current " + code
    candidates = [(event, code) for event in usable_events
                  for code, _ in session_schedule(event)
                  if code in competitive and code in all_data[int(event["RoundNumber"])]]
    if not candidates:
        expected = max((len(data['drivers']) for c, data in current.items()
                        if c.startswith('FP')), default=0)
        later = [c for c in allowed if c in current and c in {'FP2', 'FP3'}
                 and len(current[c]['drivers']) >= expected >= 3]
        if later:
            code = later[-1]
            return current[code]['drivers'], ('current ' + code
                + '; no earlier competitive roster; assumes full practice lineup is entered; '
                'use --roster for confirmed entries')
        raise ValueError("No competitive driver roster available. Supply --roster.")
    event, code = candidates[-1]
    drivers = all_data[int(event["RoundNumber"])][code]["drivers"]
    later_practice = [c for c in allowed if c in current and c in {"FP2", "FP3"}
                      and len(current[c]["drivers"]) >= len(drivers)]
    if later_practice:
        practice = later_practice[-1]
        return current[practice]["drivers"], ("current " + practice
            + "; assumes this full lineup is entered; --roster confirms replacements")
    source = (f"earlier R{int(event['RoundNumber'])} {code}; assumes unchanged entries; "
              "use --roster for confirmed replacements")
    return drivers, source


def driver_evidence(current, drivers):
    """Describe actual admission gates without reclassifying laps or fitting models."""
    report = {}
    for driver in drivers:
        name = driver['driver']; sessions = {}
        for code, data in current.items():
            participant = next((d for d in data['drivers'] if d['driver'] == name), None)
            audit = [r for r in data.get('lap_quality_audit', []) if r['driver'] == name]
            reasons = {}
            for r in audit:
                if not r['accepted']:
                    reason = r.get('reason') or 'unrecorded reason'
                    reasons[reason] = reasons.get(reason, 0) + 1
            comparisons = []
            if code.startswith('FP') or code == 'S':
                admitted = {(r['label'],r['compound']):r for r in influence.matched_pace_evidence(name,data,('short','long'))}
                for label in ['short','long']:
                    for compound in ['soft','medium','hard','intermediate','wet']:
                        key=f'{label}_{compound}'
                        count=number(participant.get(key+'_matched_laps',participant.get(label+'_matched_laps'))) if participant else np.nan
                        gap=number(participant.get(key+'_gap_pct')) if participant else np.nan
                        peers=sum(number(d.get(key+'_matched_laps',d.get(label+'_matched_laps'))) >= 2 and influence.pace_reason(d.get(key+'_gap_pct')) is None for d in data['drivers'])
                        accepted=admitted.get((label,compound))
                        reason=('admitted comparison' if accepted else 'driver absent from session' if not participant else
                                influence.pace_reason(gap) or ('matched-lap count unknown' if not np.isfinite(count) else
                                'fewer than two matched laps' if count<2 else 'fewer than four usable comparison drivers'))
                        comparisons.append(dict(kind=label,compound=compound,matched_laps=count,gap_pct=gap,
                            peers=peers,admitted=bool(accepted),score=accepted['score'] if accepted else None,reason=reason))
            sessions[code]=dict(participant_present=participant is not None,lap_timing_loaded=bool(data.get('lap_data_loaded')),
                audited_laps=len(audit),accepted_laps=sum(r['accepted'] for r in audit),excluded_or_unverified=reasons,
                identity_source=participant.get('identity_source') if participant else None,comparisons=comparisons)
        report[name]=sessions
    return dict(schema=1,drivers=json_safe(report),meaning='Admission/support facts, not causal attribution or proof of fuel/engine programme')


def explanation_score_order(values, driver):
    """Deterministic order of a complete score stage, before uncertainty."""
    if values is None or driver not in values.index or not np.isfinite(values.to_numpy(dtype=float)).all():
        return None
    order = np.lexsort((values.index.to_numpy(dtype=str), values.to_numpy(dtype=float)))
    return int(np.flatnonzero(values.index.to_numpy()[order] == driver)[0]+1)


def learned_score_explanation(booster, data, columns, share, driver, reference):
    """Exact native-tree terms, scaled by the actual learned share.

    Tree terms describe the saved native model's reference distribution. They
    are not causal effects or attributions of later field reorders/calibration.
    """
    import xgboost as xgb
    selected = [driver] + ([reference] if reference is not None else [])
    matrix = xgb.DMatrix(data.loc[selected, columns].to_numpy(dtype=np.float32), feature_names=columns)
    raw = booster.predict(matrix)
    contributions = booster.predict(matrix, pred_contribs=True)
    if (contributions.shape != (len(selected), len(columns)+1)
            or not np.isfinite(contributions).all()
            or not np.allclose(contributions.sum(axis=1), raw, atol=2e-6, rtol=2e-6)):
        raise ValueError('Native explanation contributions do not reconcile to the saved model prediction.')
    clipped = np.clip(raw, 0., 1.)
    terms = [dict(feature=col, value=number(data.loc[driver, col]),
                  missing=not np.isfinite(number(data.loc[driver, col])),
                  contribution=float(share*contributions[0, i])) for i,col in enumerate(columns)]
    result = dict(available=True, scope='native learned component only; before specialist/recovery/Sprint corrections',
        reference='native tree-path reference distribution; not a neutral driver or causal baseline',
        raw_prediction=float(raw[0]), clipped_prediction=float(clipped[0]),
        weighted_bias=float(share*contributions[0,-1]),
        clipping_correction=float(share*(clipped[0]-raw[0])), terms=terms)
    if reference is not None:
        differences = [dict(feature=col, contribution=float(share*(contributions[0,i]-contributions[1,i])),
            missing_driver=not np.isfinite(number(data.loc[driver,col])),
            missing_reference=not np.isfinite(number(data.loc[reference,col]))) for i,col in enumerate(columns)]
        result['comparison'] = dict(driver=reference, learned_score_gap=float(share*(clipped[0]-clipped[1])),
            bias_gap=float(share*(contributions[0,-1]-contributions[1,-1])),
            clipping_gap=float(share*((clipped[0]-raw[0])-(clipped[1]-raw[1]))), terms=differences)
    return result


def explain_driver(folder, driver):
    """Build a factual score trace from hash-verified saved forecast artifacts."""
    import io
    saved, manifest, _ = forecast_validation.read_saved_forecast(folder)
    info = json.loads(saved['run_info.json'])
    if forecast_validation.utc(info['as_of']) >= forecast_validation.utc(info['target_start_utc']):
        raise ValueError('Saved input cutoff is not before the target session.')
    code = str(driver).strip().upper()
    def table(name):
        if name not in saved: raise ValueError('Saved forecast lacks '+name+'; this evidence is unavailable.')
        frame=pd.read_csv(io.BytesIO(saved[name]))
        if 'driver' not in frame or frame.driver.isna().any() or frame.driver.duplicated().any():
            raise ValueError('Ambiguous saved driver identities in '+name)
        return frame.set_index('driver')
    predictions=table('predictions.csv')
    if code not in predictions.index:
        raise ValueError('Driver '+code+' is not in this forecast. Available: '+', '.join(predictions.index))
    inputs=table('prediction_inputs.csv'); details=table('simulation_details.csv'); grid=table('starting_grid.csv')
    if not set(predictions.index)==set(inputs.index)==set(details.index)==set(grid.index):
        raise ValueError('Saved explanation artifacts have different driver fields.')
    row=inputs.loc[code]; result=predictions.loc[code]; final=details.loc[code]
    val=lambda key: number(row.get(key))
    family='race' if info['target'] in ['race','sprint'] else 'qualifying'
    source_specs=[('History','history','influence_history',None),
        ('Starting grid','starting_grid','influence_grid','start_grid_norm'),
        ('Qualifying performance','grid_qualifying','influence_grid_qualifying','qualifying_grid_norm'),
        ('Earlier Sprint evidence','sprint','influence_sprint','sprint_evidence_score'),
        ('Earlier SQ result','qualifying','influence_qualifying','SQ_position_norm'),
        ('Practice comparisons','practice','influence_practice','practice_evidence_score')]
    evidence=[]
    for label,weight,value,raw in source_specs:
        w=val('influence_weight_'+weight)
        if weight=='starting_grid' and not np.isfinite(w):w=val('influence_weight_grid')
        if not np.isfinite(w):w=0.
        available=np.isfinite(val(raw)) if raw else any(np.isfinite(val(family+'_'+k)) for k in ['driver_form','team_form','related_circuit_form'])
        status=('used' if available else 'neutral history fallback') if w>0 else ('available; zero explicit weight' if available else 'missing; zero explicit weight')
        if raw is None and w>0 and not available and not all(family+'_'+k in row for k in ['driver_form','team_form','related_circuit_form']):
            status='used; underlying history details unavailable'
        evidence.append(dict(source=label,weight=float(w),score=val(value) if w>0 else None,status=status))
    steps=[];anchor=val('influence_anchor');alpha=number(info.get('active_learned_share'))
    if not np.isfinite(alpha):alpha=number(json.loads(saved['influence_policy.json']).get('learned_adjustment_share'))
    score=None;field_score=None;learned_explanation=dict(available=False, reason='no reconstructed native learned component')
    if info.get('forecast_method')=='early_season_evidence':
        score=anchor;alpha=0.;field_score=inputs.influence_anchor.copy()
    elif np.isfinite(alpha):
        import xgboost as xgb
        columns=info.get('model_features',[])
        if not columns or not set(columns).issubset(inputs.columns):raise ValueError('Saved native model inputs are incomplete.')
        booster=xgb.Booster();booster.load_model(bytearray(saved['model.json']))
        raw_field=booster.predict(xgb.DMatrix(inputs[columns].to_numpy(dtype=np.float32),feature_names=columns))
        field_score=(1-alpha)*inputs.influence_anchor+alpha*np.clip(raw_field,0.,1.)
        raw=float(raw_field[inputs.index.get_loc(code)])
        score=(1-alpha)*anchor+alpha*np.clip(raw,0.,1.)
        ordered=predictions.sort_values('predicted_position').index.tolist()
        location=ordered.index(code)
        reference=ordered[location-1] if location else (ordered[1] if len(ordered)>1 else None)
        learned_explanation=learned_score_explanation(booster,inputs,columns,alpha,code,reference)
        learned_explanation['anchor_reference_shift']=learned_explanation['weighted_bias']-alpha*anchor
        if reference is not None:
            comparison=learned_explanation['comparison']
            comparison['explicit_score_gap']=float((1-alpha)*(anchor-inputs.loc[reference,'influence_anchor']))
            comparison['base_score_gap']=float(score-field_score.loc[reference])
            comparison['final_score_gap']=float(final['score']-details.loc[reference,'score'])
            comparison['later_correction_gap']=comparison['final_score_gap']-comparison['base_score_gap']
    base_reconstructed = score is not None
    def order_step(step, before, after):
        nonlocal field_score
        if before is not None and after is not None and set(before.index)==set(predictions.index)==set(after.index):
            if steps and field_score is not None and not np.allclose(
                    field_score.loc[before.index], before, atol=1e-6, rtol=1e-6):
                raise ValueError('Saved field trace does not reconcile between score stages.')
            step.update(order_before=explanation_score_order(before,code),order_after=explanation_score_order(after,code))
            field_score=after.copy()
        return step
    if score is not None:
        steps.append(order_step(dict(stage='Learned model' if alpha else 'Early evidence fallback',before=anchor,after=score,change=score-anchor),inputs.influence_anchor,field_score))
    for flag,name in [('qualifying_front','qualifying_front.csv'),('sprint_specialist','sprint_front.csv'),('race_specialist','race_front.csv')]:
        if info.get(flag,{}).get('active'):
            audit_field=table(name);audit=audit_field.loc[code];before=number(audit['base_score']);after=number(audit['final_score'])
            if score is not None and not np.isclose(score,before,atol=1e-6):raise ValueError('Saved specialist trace does not match its input score.')
            steps.append(order_step(dict(stage=flag.replace('_',' '),before=before,after=after,change=after-before,selected=bool(audit['selected'])),audit_field.base_score,audit_field.final_score));score=after
    recovery_reason=None
    if info.get('recovery',{}).get('active') and 'recovery_final_score' in row:
        before=val('recovery_base_score');after=val('recovery_final_score')
        if score is not None and not np.isclose(score,before,atol=1e-6):raise ValueError('Saved recovery trace does not match its input score.')
        if val('recovery_grid_known')!=1:recovery_reason='independent starting grid unavailable'
        elif bool(grid.loc[code].get('pit_lane')==True):recovery_reason='confirmed pit-lane starter excluded'
        elif after==before:recovery_reason='no bounded recovery score change; not a claim that recovery is impossible'
        else:recovery_reason='bounded adjustment from saved qualifying/form/long-run evidence'
        steps.append(order_step(dict(stage='Recovery',before=before,after=after,change=after-before,reason=recovery_reason),inputs.recovery_base_score,inputs.recovery_final_score));score=after
    if info.get('sprint_calibration',{}).get('active'):
        with np.load(io.BytesIO(saved['sprint_calibration.npz']),allow_pickle=False) as state:
            drivers=state['drivers'].tolist()
            if len(drivers)!=len(set(drivers)) or set(drivers)!=set(predictions.index):raise ValueError('Saved Sprint adjustment driver field is inconsistent.')
            i=drivers.index(code);before=float(state['base_scores'][i]);after=float(state['adjusted_scores'][i])
            before_field=pd.Series(state['base_scores'],index=drivers)
            after_field=pd.Series(state['adjusted_scores'],index=drivers)
        if score is not None and not np.isclose(score,before,atol=1e-6):raise ValueError('Saved Sprint trace does not match its input score.')
        steps.append(order_step(dict(stage='Sprint residual adjustment',before=before,after=after,change=after-before),before_field,after_field));score=after
    if score is not None and not np.isclose(score,float(final['score']),atol=1e-6):raise ValueError('Explanation trace does not reconcile to final score.')
    if field_score is not None and set(field_score.index)==set(details.index) and not np.allclose(
            field_score.loc[details.index], details.score, atol=1e-6, rtol=1e-6):
        raise ValueError('Saved field trace does not reconcile to final scores.')
    sessions=None
    if 'driver_evidence.json' in saved:
        record=json.loads(saved['driver_evidence.json'])
        if record.get('schema')!=1 or code not in record.get('drivers',{}):raise ValueError('Invalid driver-evidence record.')
        sessions=record['drivers'][code]
    return json_safe(dict(driver=code,name=result.get('name',code),event=info['event'],target=info['target'],
        cutoff=info['as_of'],used_sessions=info.get('used_sessions',[]),roster_source=info.get('roster_source','not recorded'),
        predicted_position=int(result['predicted_position']),mean_position=float(final['mean_position']),
        grid=grid.loc[code].to_dict(),history_weekends=val(family+'_history_weekends'),
        evidence=evidence,explicit_score=anchor,learned_share=alpha,steps=steps,final_score=float(final['score']),
        history=dict(driver_form=val(family+'_driver_form'),driver_weekends=val(family+'_history_weekends'),
            team_form=val(family+'_team_form'),team_weekends=val(family+'_team_history_weekends'),
            related_circuit_form=val(family+'_related_circuit_form'),related_weekends=val(family+'_related_circuit_weekends')),
        trace_reconciled=base_reconstructed and score is not None,sessions=sessions,model_features=info.get('model_features',[]),
        learned_explanation=learned_explanation,
        score_order=explanation_score_order(details.score,code),
        uncertainty=info.get('simulation_uncertainty',{}),
        model_inputs={key:val(key) for key in info.get('model_features',[])},
        missing_model_inputs=[k for k in info.get('model_features',[]) if not np.isfinite(val(k))],
        caveat='Recorded inputs and score changes; not causal explanations. Shares are uncalibrated. Scores are not positions.'))


def print_driver_explanation(report):
    def number_text(value,fmt='.4f'):
        return format(float(value),fmt) if value is not None else 'unavailable'
    print(f"\n{report['driver']} — {report['name']}: predicted P{report['predicted_position']}, mean {report['mean_position']:.2f}")
    print(f"{report['event']} / {report['target']} | cutoff {report['cutoff']}")
    print('Sessions available before cutoff: '+(', '.join(report['used_sessions']) or 'none'))
    print('Roster: '+report['roster_source'])
    grid=report['grid'];pit=grid.get('pit_lane')
    print('Starting grid: '+('not applicable for this session' if grid.get('source')=='not applicable' else 'pit lane' if pit is True else number_text(grid.get('grid_position'),'.0f'))+
          '; qualifying/SQ position: '+number_text(grid.get('qualifying_position'),'.0f')+'; source: '+str(grid.get('source','unavailable')))
    history=report['history']
    print('Earlier form scores (lower is better): driver '+number_text(history['driver_form'])+' ('+number_text(history['driver_weekends'],'.0f')+' weekends); team '+number_text(history['team_form'])+'; related circuits '+number_text(history['related_circuit_form'])+' ('+number_text(history['related_weekends'],'.0f')+' weekends).')
    print('Explicit evidence mix (before the learned adjustment; lower scores are better):')
    for e in report['evidence']:
        print(f"  {e['source']}: {100*e['weight']:.1f}% | score {number_text(e['score'])} | {e['status']}")
    print('Learned-model blend share: '+number_text(100*report['learned_share'] if report['learned_share'] is not None else None,'.1f')+'% (separate from the explicit mix).')
    learned=report.get('learned_explanation',{})
    if learned.get('available'):
        labels={'influence_history':'Historical form','influence_grid':'Starting grid',
                'influence_grid_qualifying':'Qualifying performance','influence_qualifying':'Earlier SQ result',
                'influence_sprint':'Earlier Sprint evidence','influence_practice':'Practice comparisons',
                'start_grid_norm':'Starting position','qualifying_grid_norm':'Qualifying position'}
        print('Learned component: largest contributions relative to its reference score (negative helps, positive hurts):')
        for term in sorted(learned['terms'],key=lambda t:abs(t['contribution']),reverse=True)[:3]:
            state=('; missing input, handled by the model' if term['missing'] else
                   '; available' if term['feature'].endswith('_available') and term['value']==1 else
                   '; unavailable' if term['feature'].endswith('_available') and term['value']==0 else '')
            print(f"  {labels.get(term['feature'],term['feature'].replace('_',' '))}: {term['contribution']:+.4f}"
                  + state)
        if abs(learned['clipping_correction'])>1e-8:
            print(f"  Score-bound correction: {learned['clipping_correction']:+.4f}.")
        comparison=learned.get('comparison')
        if comparison:
            gap=comparison['learned_score_gap']
            print(f"  Compared with {comparison['driver']}, this learned component "
                  + (f"favours {report['driver']}" if gap<0 else f"favours {comparison['driver']}" if gap>0 else 'is tied')
                  + f" (score gap {gap:+.4f}); explicit evidence and later corrections also affect the result.")
    for step in report['steps']:
        print(f"  {step['stage']}: {number_text(step['before'])} -> {number_text(step['after'])} (change {step['change']:+.4f})")
        if step.get('order_before') is not None and step.get('order_after') is not None:
            print(f"    Order by score: P{step['order_before']} -> P{step['order_after']} across the saved field, before simulation uncertainty.")
        if 'selected' in step:print('    '+('Inside the specialist selection' if step['selected'] else 'Outside the specialist selection'))
        if step.get('reason'):print('    '+step['reason'])
    if report['sessions'] is None:
        print('Detailed session exclusions unavailable in this older saved forecast.')
    else:
        print('Session evidence (an admitted comparison can still have zero explicit weight):')
        for code,data in report['sessions'].items():
            good=[v for v in data['comparisons'] if v['admitted']]
            audit_text=f"{data['accepted_laps']}/{data['audited_laps']} audited laps accepted" if data['audited_laps'] else 'no recorded lap audit (not a zero-lap claim)'
            print(f"  {code}: {'driver present' if data['participant_present'] else 'driver absent'}; {audit_text}; {len(good)} admitted compound/run comparisons.")
            for v in good:print(f"    {v['kind']} {v['compound']}: {v['matched_laps']:g} matched laps, {v['peers']} comparison drivers; recorded comparable gap {v['gap_pct']:.3f}%.")
            reasons={v['reason'] for v in data['comparisons'] if not v['admitted']}
            if reasons:print('    Unavailable comparisons: '+'; '.join(sorted(reasons)))
            if data['excluded_or_unverified']:print('    Lap exclusions: '+'; '.join(f'{k}: {v}' for k,v in data['excluded_or_unverified'].items()))
    if not report['trace_reconciled']:print('Full base-score reconstruction unavailable for this legacy forecast.')
    if report.get('score_order') is not None:
        print(f"Final order by score: P{report['score_order']}; displayed prediction: P{report['predicted_position']} by mean simulated position.")
    print(report['caveat'])


def show_driver_explanations(folder, drivers):
    requested=[d.strip().upper() for d in drivers]
    if 'ALL' in requested:
        saved,_,_=forecast_validation.read_saved_forecast(folder)
        import io
        available=pd.read_csv(io.BytesIO(saved['predictions.csv'])).driver.tolist()
        unknown=set(requested)-set(available)-{'ALL'}
        if unknown:raise ValueError('Unknown driver codes: '+', '.join(sorted(unknown)))
        requested=available
    reports=[explain_driver(folder,d) for d in dict.fromkeys(requested)]
    for report in reports:print_driver_explanation(report)
    return reports


@reuse_fits_for_run
def run(args):
    now = pd.Timestamp.now(tz="UTC")
    if args.as_of:
        now = pd.to_datetime(args.as_of, utc=True, errors="raise")
        if now > pd.Timestamp.now(tz="UTC"):
            raise ValueError("--as-of cannot be in the future.")
    schedule_client = openf1_data.Client(CACHE_ROOT, args.offline, args.refresh)
    schedule = schedule_client.schedule(args.year)
    schedule = schedule[schedule.RoundNumber > 0].sort_values("RoundNumber")
    if args.list_races:
        print(schedule[["RoundNumber", "EventName", "Location"]].to_string(index=False))
        return
    event = select_event(schedule, args.race)
    target = MODES[args.session]
    allowed = allowed_before(event, target)
    starts = dict(session_schedule(event))
    if target not in starts:
        raise ValueError("That session is not on this event's schedule (perhaps this is not a Sprint weekend).")
    target_start = starts[target]
    if pd.isna(target_start):
        raise ValueError("Target session start time is unavailable; cannot establish a safe cutoff.")
    if now >= target_start:
        print(f"The scheduled start for {args.session} has passed.")
        print("It may be ongoing or finished; live status is not checked.")
        print("Continue using only completed sessions from before the target?")

        try:
            answer = input("Continue? [y/N]: ").strip().casefold()
        except EOFError:
            raise ValueError(
                "No confirmation received. Run interactively or supply "
                "--as-of before the target start."
            ) from None

        if answer not in {"y", "yes"}:
            raise ValueError("Prediction cancelled.")

        now = target_start - pd.Timedelta(seconds=1)
        print(f"Pre-session replay cutoff: {now.isoformat()}")
    tracks = read_tracks(args.tracks)
    store = Store(args.year, now, args.refresh, args.offline,
                  getattr(args, "rebuild_summaries", False))
    if target == 'SQ':
        store.pace_function = sprint_qualifying_pace_summary
    store.client.provenance.update(schedule_client.provenance)
    print(f"Target: {args.year} {event['EventName']} / {args.session}. Cutoff: {now.isoformat()}")
    entry_store = grid_sources.EntryStore(CACHE_ROOT, args.offline, args.refresh)
    entry_record = None if args.roster else entry_store.resolve(args.year, event, target, now)
    store.confirmed_entries = {int(event['RoundNumber']): entry_record} if entry_record else {}
    current = {}
    for code in allowed:
        data = store.get(event, code)
        if data:
            current[code] = data
    print("This weekend's inputs: " + (", ".join(current) if current else "none; using earlier performance only"))
    for code, data in current.items():
        audit = data.get('lap_quality_audit', [])
        if audit:
            print(f"  {code} OpenF1 derived lap quality: {sum(r['accepted'] for r in audit)}/{len(audit)} accepted ({data.get('quality_policy')}).")
            unknown = sum(r.get('quality_state') == 'unverified' for r in audit)
            print(f"  {code} missing/unverified evidence: {unknown} laps; reasons in lap_quality.csv.")
        if code.startswith("FP") or code == "S":
            short = sum(
                number(d.get("short_matched_laps", 0)) > 0
                for d in data["drivers"]
            )
            long = sum(
                number(d.get("long_matched_laps", 0)) > 0
                for d in data["drivers"]
            )
            print(
                f"  {code} matched pace: "
                f"short {short}/{len(data['drivers'])}; "
                f"long {long}/{len(data['drivers'])} drivers"
            )
            labels = ('long',) if code == 'S' else (('long', 'short') if target in RACE_TYPES else ('short',))
            usable = sum(np.isfinite(influence.pace_score(d['driver'], data, labels)) for d in data['drivers'])
            print(f"  {code} usable pace evidence after quality/support checks: {usable}/{len(data['drivers'])} drivers")
    previous = schedule[schedule.RoundNumber < int(event["RoundNumber"])].to_dict("records")
    all_data, usable_events, requested_rounds = {}, [], []
    for past in previous:
        # Some earlier rounds may also still be in the future for a distant target.
        if not any(pd.notna(t) and t < now for _, t in session_schedule(past)):
            continue
        rnd = int(past["RoundNumber"])
        requested_rounds.append(rnd)
        #print(f"Loading earlier weekend R{rnd}: {past['EventName']}", flush=True)
        available = {}
        for code, _ in session_schedule(past):
            # Labels/history need competitive sessions. Practice is downloaded
            # only when that practice type is present in the current input stage.
            if code in {"Q", "SQ", "S", "R"} or code in current:
                data = store.get(past, code)
                if data:
                    available[code] = data
        if available:
            all_data[rnd] = available
            usable_events.append(past)
    if not usable_events and int(event['RoundNumber']) > 4:
        raise ValueError("No earlier season data could be loaded.")
    family = RACE_TYPES if target in RACE_TYPES else {"Q", "SQ"}
    sq_model = influence.sprint_qualifying_mode(target, current)
    front_model = influence.qualifying_front_mode(target, current)
    sprint_active = influence.sprint_specialist_mode(target, current)
    race_active = influence.race_specialist_mode(target, current)
    frame, history = training_rows(usable_events, all_data, family, set(current), tracks,
                                   sprint_qualifying=sq_model, qualifying_front=front_model,
                                   sprint_specialist=sprint_active, race_specialist=race_active)
    if frame.empty and int(event['RoundNumber']) > 4:
        raise ValueError("No valid historical labels available for this prediction type.")
    if frame.empty:
        frame = pd.DataFrame(columns=['event_round', 'target_session', 'label', 'driver']
                             + influence.RACE_MODEL_COLUMNS
                             + (influence.POLE_MODEL_COLUMNS if front_model else [])
                             + (influence.SPRINT_MODEL_COLUMNS if sprint_active else [])
                             + (influence.RACE_LONG_MODEL_COLUMNS if race_active else []))
    early = int(event['RoundNumber']) <= 4 and frame.event_round.nunique() < 4
    if front_model and not early and not (frame.label.eq(0).any() and frame.label.ne(0).any()):
        front_model = False
        print('Pole correction unavailable: earlier original pole/non-pole labels are insufficient; retaining base model.')
    # Official, time-gated entries are independent of practice participation.
    roster_audit = dict(confirmed=False, selected=None, warnings=entry_store.warnings,
                        fallback='legacy competitive/practice assumption', identity_only=True)
    if args.roster:
        roster = pd.read_csv(args.roster, encoding="utf-8-sig")
        if not {"driver", "team"}.issubset(roster.columns) or roster.driver.isna().any():
            raise ValueError("Roster CSV needs identified driver,team columns (name is optional).")
        roster["driver"] = roster.driver.astype(str).str.strip().str.upper()
        roster["name"] = roster["name"] if "name" in roster else roster.driver
        for field in ["name", "team"]:
            roster[field] = roster[field].map(lambda value:value.strip() if isinstance(value,str) else value)
        drivers = grid_sources.validate_roster(roster[["driver", "name", "team"]].to_dict("records"))
        roster_source = str(args.roster)
        roster_audit.update(confirmed=True, fallback=None, selected=dict(source='manual',
            url=str(args.roster), sha256=hashlib.sha256(args.roster.read_bytes()).hexdigest(),
            known_utc=now.isoformat(), timing='user-supplied roster asserted for this cutoff'))
    else:
        fallback = None
        try:
            fallback, roster_source = prediction_roster(current, allowed, usable_events, all_data)
        except ValueError:
            if entry_record is None: raise
        if entry_record:
            catalogue = list(fallback or []) + [d for data in current.values() for d in data['drivers']]
            drivers = grid_sources.entry_roster(entry_record, catalogue)
            roster_source = 'dated FIA entry list: ' + entry_record['known_utc']
            roster_audit.update(confirmed=True, selected=entry_record, fallback=None)
            later = grid_sources.newer_competitive_roster(current, allowed, event, entry_record, now)
            if later:
                drivers = later['drivers']
                roster_source = 'complete current '+later['session']+' roster supersedes older entry list'
                roster_audit['warnings'].append('Completed competitive roster differs from the older FIA entry list; using the later complete session.')
                roster_audit['selected'] = later
        else:
            drivers = fallback
    grid_sources.validate_roster(drivers)
    names = [d["driver"] for d in drivers]
    unknown={code.strip().upper() for code in (getattr(args,"explain",None) or [])}-set(names)-{"ALL"}
    if unknown:raise ValueError("Explanation driver not in this roster: "+", ".join(sorted(unknown)))
    print("Roster: " + roster_source)
    for warning in roster_audit['warnings']:
        print('Roster warning: ' + warning)
    practice_only = sorted({d['driver'] for code,data in current.items() if code.startswith('FP')
                            for d in data['drivers']} - set(names))
    roster_audit['practice_only_drivers'] = practice_only
    if practice_only:
        print('Practice-only drivers outside the entry list: ' + ', '.join(practice_only))
    inputs = pd.DataFrame([features(d, target, event, history, current, tracks,
        sprint_qualifying=sq_model, qualifying_front=front_model,
        sprint_specialist=sprint_active, race_specialist=race_active) for d in drivers])
    grid_record = None
    grid_warnings = []
    grid_retry_events = []
    grid_mode = getattr(args, 'grid_source', 'auto')
    qualifying_code = 'Q' if target == 'R' else 'SQ'
    if args.grid and (target not in RACE_TYPES or qualifying_code not in current):
        raise ValueError("Use --grid only for a race after its qualifying data is available.")
    if target in RACE_TYPES:
        if args.grid:
            grid_record = grid_sources.manual_grid(args.grid, drivers, now)
        elif qualifying_code in current and grid_mode != 'qualifying':
            grid_store = grid_sources.GridStore(CACHE_ROOT, args.offline, args.refresh)
            grid_record = grid_store.resolve(args.year, event, target, drivers, now,
                live=not args.as_of and pd.Timestamp.now(tz='UTC') < target_start)
            grid_warnings = grid_store.warnings
            grid_retry_events = getattr(grid_store,'retry_events',[])
        if grid_record:
            grid_sources.apply_grid(inputs, drivers, grid_record)
            known_grid = {r['driver'] for r in grid_record['rows']}
            inputs['recovery_grid_known'] = [float(name in known_grid) for name in names]
            print(f"Starting grid: {grid_record['source']} ({grid_record['url']}).")
            pit_drivers = [r['driver'] for r in grid_record['rows'] if r.get('pit_lane') is True]
            if pit_drivers:
                print('Pit-lane starters: ' + ', '.join(pit_drivers) + '; back-of-field score, exit order/delay not modelled.')
            if any(r.get('pit_lane') is None for r in grid_record['rows']):
                print('This grid source does not identify pit-lane starters; status is unknown.')
            if grid_record.get('conflicts'):
                print('Grid sources disagree; using the higher-priority source. See grid_sources.json.')
        else:
            print('Starting grid: qualifying order fallback; penalties/pit-lane changes are not confirmed.'
                  if qualifying_code in current else 'Starting grid unavailable: qualifying has not loaded.')
            if grid_warnings:
                print('Published grid unavailable at cutoff; details saved in grid_sources.json.')
    for value, field in ((args.air_temp, "known_air_temp"), (args.wet, "known_rain")):
        if value is not None:
            inputs[field] = value
    if args.air_temp is not None or args.wet is not None:
        print("Weather scenario recorded for diagnostics; it does not change this version's prediction.")
    target_track = tracks.get(event["Location"], {})
    if not (any(np.isfinite(number(target_track.get(k))) for k in TRACK_SCALES)
            or any(target_track.get(k) for k in GROUP_COLUMNS)):
        print("No usable target circuit descriptors in tracks.csv.")
    circuit_columns = inputs.filter(regex=r"_(similar_tracks|related_circuit_form|section_gap_pct)$")
    if circuit_columns.isna().all().all():
        print("Circuit suitability unavailable: insufficient geometry or matching historical weekends.")
    # Legacy cached section evidence is intentionally ignored in normal runs.
    section_profile, section_evidence = [], []
    print(
        f"{'Available history:' if early else 'Training on'} {len(frame)} driver-session examples "
        f"from {frame.event_round.nunique()} earlier weekends."
    )
    coverage = {
        "training_rounds": sorted(int(r) for r in frame.event_round.unique()),
        "requested_earlier_rounds": requested_rounds,
        "current_sessions_with_lap_timing": [code for code, data in current.items() if data.get("lap_data_loaded", False)],
        "classification_only_current_sessions": [code for code, data in current.items() if not data.get("lap_data_loaded", False)],
    }
    coverage["incomplete"] = (len(coverage["training_rounds"]) < len(requested_rounds)
                              or bool(coverage["classification_only_current_sessions"]))
    timing_sessions = ", ".join(coverage["current_sessions_with_lap_timing"]) or "none"
    print(f"{'History' if early else 'Training'} coverage: {len(coverage['training_rounds'])}/{len(requested_rounds)} earlier weekends; "
          f"current sessions with lap timing: {timing_sessions}.")
    if coverage["incomplete"]:
        print("Incomplete data coverage: inspect run_info.json alongside these experimental rankings.")
    print("Section pace: disabled; excluded from model training and predictions.")
    if target in RACE_TYPES:
        print("Grid evidence budget: equal starting-grid / qualifying-performance split when both are available.")
    inputs = inputs.assign(**pd.DataFrame([
        influence.add_influence(row, target) for row in inputs.to_dict('records')]))
    if sprint_active:
        inputs = inputs.assign(**pd.DataFrame([
            influence.sprint_specialist_inputs(row, target) for row in inputs.to_dict('records')]))
    if race_active:
        inputs = inputs.assign(**pd.DataFrame([
            influence.race_specialist_inputs(row, target) for row in inputs.to_dict('records')]))
    comparisons = []
    practice_model = influence.qualifying_practice_mode(target, current)
    if early:
        model, columns, sigma, tests = early_season_model(inputs)
    else:
        model, columns, sigma, tests = train_and_check(
            frame, target, comparison_rows=comparisons, qualifying_practice=practice_model,
            sprint_qualifying=sq_model, qualifying_front=front_model,
            sprint_specialist=sprint_active, race_specialist=race_active)
    if sq_model:
        print('Sprint qualifying: FP1 compound comparisons and earlier SQ history; '
              + ('early evidence fallback.' if early else 'dedicated learned score.'))
        print(f"  FP1 SQ comparisons admitted for {int(inputs.sq_fp1_available.sum())}/{len(inputs)} drivers; "
              'all validated tyre ages, matched within age/time bands.')
    scores = model.predict(inputs[columns])
    front_policy = influence.qualifying_front_policy(active=front_model, trained=not early)
    pole_model = None
    front_audit = None
    if front_model:
        if early:
            class PoleEvidence:
                def predict(self, data):
                    return data['pole_influence_anchor'].to_numpy(float)
                def save_model(self, path):
                    Path(path).write_text(json.dumps(dict(model_type='qualifying_pole_evidence',
                        trained=False, column='pole_influence_anchor')), encoding='utf-8')
            pole_model = PoleEvidence()
        else:
            pole_model = fit(frame, influence.POLE_MODEL_COLUMNS)
        auxiliary = pole_model.predict(inputs[influence.POLE_MODEL_COLUMNS])
        base_scores = scores.copy()
        scores = influence.reorder_qualifying_front(base_scores, auxiliary, np.asarray(names))
        members = np.lexsort((np.asarray(names), base_scores))[:influence.POLE_FRONT_SIZE]
        front_audit = pd.DataFrame(dict(driver=names, base_score=base_scores,
            specialist_score=auxiliary, final_score=scores,
            selected=[i in members for i in range(len(names))]))
        print('Qualifying: the pole model reorders the predicted top five after FP3; other scores are retained.')
    sprint_policy = influence.sprint_specialist_policy(active=sprint_active, trained=not early)
    sprint_model = None
    sprint_audit = None
    if sprint_active:
        if early:
            class SprintEvidence:
                def predict(self, data):
                    return data['sp_influence_anchor'].to_numpy(float)
                def save_model(self, path):
                    Path(path).write_text(json.dumps(dict(model_type='sprint_evidence',
                        trained=False, column='sp_influence_anchor')), encoding='utf-8')
            sprint_model = SprintEvidence()
        else:
            sprint_model = fit(frame, influence.SPRINT_MODEL_COLUMNS)
        auxiliary = sprint_model.predict(inputs[influence.SPRINT_MODEL_COLUMNS])
        base_scores = scores.copy()
        scores = influence.reorder_sprint_front(base_scores, auxiliary, np.asarray(names))
        members = np.lexsort((np.asarray(names), base_scores))[:influence.SPRINT_FRONT_SIZE]
        sprint_audit = pd.DataFrame(dict(driver=names, base_score=base_scores,
            specialist_score=auxiliary, final_score=scores,
            selected=[i in members for i in range(len(names))]))
        print('Sprint: the specialist reorders the predicted top eight after FP1/SQ; '
              + ('evidence-only fallback.' if early else 'separate Sprint/GP history and FP1 pace.'))
    race_policy = influence.race_specialist_policy(active=race_active, trained=not early)
    race_score_model = race_long_model = None
    race_audit = None
    if race_active:
        if early:
            class RaceEvidence:
                def predict(self, data):
                    return data['gp_influence_anchor'].to_numpy(float)
                def save_model(self, path):
                    Path(path).write_text(json.dumps(dict(model_type='gp_race_evidence',
                        trained=False, column='gp_influence_anchor')), encoding='utf-8')
            race_score_model = race_long_model = RaceEvidence()
        else:
            race_score_model = fit(frame, influence.RACE_SCORE_MODEL_COLUMNS)
            race_long_model = fit(frame, influence.RACE_LONG_MODEL_COLUMNS)
        first = race_score_model.predict(inputs[influence.RACE_SCORE_MODEL_COLUMNS])
        second = race_long_model.predict(inputs[influence.RACE_LONG_MODEL_COLUMNS])
        vote = influence.race_specialist_ranks(first, second)
        base_scores = scores.copy()
        scores = influence.reorder_race_front(base_scores, vote, np.asarray(names))
        members = np.lexsort((np.asarray(names), base_scores))[:influence.RACE_FRONT_SIZE]
        race_audit = pd.DataFrame(dict(driver=names, base_score=base_scores,
            score_model_score=first, long_model_score=second, specialist_score=vote,
            final_score=scores, selected=[i in members for i in range(len(names))]))
        print('GP race: score and long-run specialists reorder the predicted top three after FP1/Sprint/Q; '
              + ('evidence-only fallback.' if early else 'base score values and uncertainty retained.'))
    recovery_policy = influence.recovery_policy(active=target in RACE_TYPES)
    if target in RACE_TYPES:
        base_scores = scores.copy()
        scores = influence.recovery_scores(base_scores, inputs.to_dict('records'), target)
        inputs['recovery_base_score'] = base_scores
        inputs['recovery_final_score'] = scores
        inputs['recovery_score_change'] = scores - base_scores
        print(f"Recovery: bounded evidence adjustment for {int(np.sum(scores != base_scores))}/{len(scores)} drivers; "
              'requires an independently known grid; confirmed pit starters excluded.')
    # Keep the original fixed early-season assumption. The race-family law is
    # supported by earlier-event-only comparisons once a native model is fitted.
    noise = 'gumbel' if target in RACE_TYPES and not early else 'normal'
    scores, posterior_covariance, sprint_calibration_policy, calibration_state = sprint_calibration(
        frame, inputs, scores, sigma, target, early, int(event['RoundNumber']))
    if sprint_calibration_policy['active']:
        noise = 'normal'
        print('Sprint calibration: earlier-weekend errors adjust scores and joint uncertainty; base backtests exclude this final adjustment.')
    rank_policy = rank_probability_policy(getattr(model, 'probability_records', []),
        sigma, target, early, int(event['RoundNumber']), inputs)
    if rank_policy['active']:
        win, top3, average, positions = simulate_rank_probabilities(scores, args.simulations, rank_policy)
        print('Simulation probabilities: winner and podium spreads averaged over earlier published outcomes; model scores unchanged.')
    else:
        win, top3, average, positions = simulate(scores, sigma, args.simulations,
            return_positions=True, noise=noise, covariance=posterior_covariance)
    uncertainty = simulation_uncertainty(sigma, args.simulations, getattr(model, 'uncertainty_report', None), noise=noise)
    uncertainty['rank_probability_policy'] = rank_policy
    if rank_policy['active']:
        uncertainty.update(noise='stagewise Plackett-Luce posterior mixture', noise_law='stagewise_plackett_luce',
            gumbel_scale=None, sigma_basis='base residual sigma anchors the temperature prior and remaining-field spread',
            mean_position_basis='analytic expectation under saved stagewise probability mixture')
    if sprint_calibration_policy['active']:
        uncertainty.update(noise='joint Gaussian posterior score noise', noise_law='joint_normal',
            sigma_basis='base residual sigma; marginal posterior spreads saved in sprint_calibration.npz',
            mean_position_basis='analytic expectation under saved joint Gaussian covariance',
            calibration=sprint_calibration_policy)
    if uncertainty['small_sample_warning']:
        print('Low simulation count: shares and close-call estimates can vary more with sampling; this does not measure real-world accuracy.')
    output, simulation_details = prediction_tables(drivers, scores, win, top3, average, positions, target)
    folder = OUTPUT_ROOT / f"{args.year}_{int(event['RoundNumber']):02d}_{args.session}" / "latest"
    folder.mkdir(parents=True, exist_ok=True)
    quality_rows = [dict(session=code, policy=data.get('quality_policy'), **row)
                    for code, data in current.items() for row in data.get('lap_quality_audit', [])]
    pd.DataFrame(quality_rows, columns=['session','policy','driver','lap_number','accepted','quality_state','reason',
        'compound','stint','tyre_age_at_start','derived_tyre_life','freshness_basis','tyre_evidence_issue','scheduled_elapsed_seconds']).to_csv(
        folder / 'lap_quality.csv', index=False)
    if calibration_state is not None:
        np.savez(folder / 'sprint_calibration.npz', **calibration_state,
                 drivers=np.asarray(names, dtype=str))
    output.to_csv(folder / "predictions.csv", index=False)
    simulation_details.to_csv(folder / 'simulation_details.csv', index=False)
    frame.to_csv(folder / "training.csv", index=False)
    inputs.assign(driver=names).to_csv(folder / "prediction_inputs.csv", index=False)
    grid_audit = dict(mode=grid_mode, selected=grid_record, warnings=grid_warnings,
                      fallback='qualifying order' if target in RACE_TYPES and grid_record is None else None)
    (folder / 'grid_sources.json').write_text(json.dumps(json_safe(grid_audit), indent=2), encoding='utf-8')
    grid_map = {r['driver']: r for r in grid_record['rows']} if grid_record else {}
    pd.DataFrame([dict(driver=d, qualifying_position=(inputs.iloc[i].qualifying_grid_norm*(len(names)-1)+1)
                      if np.isfinite(inputs.iloc[i].qualifying_grid_norm) else None,
                      grid_position=grid_map[d]['position'] if d in grid_map else
                          (inputs.iloc[i].start_grid_norm*(len(names)-1)+1 if np.isfinite(inputs.iloc[i].start_grid_norm) else None),
                      pit_lane=grid_map.get(d, {}).get('pit_lane'),
                      grid_score=inputs.iloc[i].start_grid_norm,
                      source=grid_record['source'] if grid_record else
                          ('qualifying fallback' if target in RACE_TYPES else 'not applicable'))
                  for i,d in enumerate(names)]).to_csv(folder/'starting_grid.csv',index=False)
    metric_columns = ['winner_eligible','top3_eligible','ranking_eligible','reason']
    pd.DataFrame(tests, columns=['round','session','pick','actual','correct','mean_rank_error','top3_hits'] + metric_columns).to_csv(folder / "backtest.csv", index=False)
    pd.DataFrame(comparisons, columns=['round','session','method','eligible','drivers','pick','actual','correct','mean_rank_error','top3_hits'] + metric_columns).to_csv(folder / 'backtest_comparisons.csv', index=False)
    model.save_model(folder / "model.json")
    if pole_model is not None:
        pole_model.save_model(folder / 'pole_model.json')
        front_audit.to_csv(folder / 'qualifying_front.csv', index=False)
    if sprint_model is not None:
        sprint_model.save_model(folder / 'sprint_model.json')
        sprint_audit.to_csv(folder / 'sprint_front.csv', index=False)
    if race_score_model is not None:
        race_score_model.save_model(folder / 'race_score_model.json')
        race_long_model.save_model(folder / 'race_long_model.json')
        race_audit.to_csv(folder / 'race_front.csv', index=False)
    active_policy = influence.policy(sprint_qualifying=sq_model, trained=not early)
    active_policy['sprint_specialist'] = sprint_policy
    active_policy['race_specialist'] = race_policy
    active_policy['recovery'] = recovery_policy
    (folder / "influence_policy.json").write_text(json.dumps(active_policy, indent=2), encoding="utf-8")
    inputs[[c for c in inputs if c.startswith('influence_')]].assign(driver=names).to_csv(
        folder / "session_influence.csv", index=False)
    pace_rejections = []
    for session_code, data in current.items():
        for participant in data['drivers']:
            for key, value in participant.items():
                if key.startswith(('short_', 'long_')) and key.endswith('_gap_pct'):
                    reason = influence.pace_reason(value)
                    if reason and reason != 'missing':
                        pace_rejections.append(dict(session=session_code, driver=participant['driver'], feature=key,
                                                    value=value, reason=reason))
    pd.DataFrame(pace_rejections, columns=['session','driver','feature','value','reason']).to_csv(
        folder / "pace_rejections.csv", index=False)
    matches = []
    for past in usable_events:
        similarity, contributions = circuit_group_match(
            tracks.get(event["Location"], {}), tracks.get(past["Location"], {}))
        distance = int(event["RoundNumber"]) - int(past["RoundNumber"])
        in_window = 0 < distance <= influence.HISTORY_WEEKENDS
        matches.append({"round": int(past["RoundNumber"]), "location": past["Location"],
                        "similarity": similarity,
                        "recency_factor": 0.85 ** distance,
                        "within_history_window": in_window,
                        "historical_weight": similarity * 0.85 ** distance if in_window else 0.,
                        **contributions})
    pd.DataFrame(matches).to_csv(folder / "circuit_matches.csv", index=False)
    evidence_columns = ["driver", "family", "target_section", "kind", "target_share", "condition",
                        "historical_round", "historical_session", "historical_location",
                        "match_score", "source_factor", "session_weight", "weekend_weight",
                        "weight", "accepted", "gap_pct", "candidate_sections",
                        "candidate_gap_min_pct", "candidate_gap_max_pct"]
    pd.DataFrame(section_evidence, columns=evidence_columns).to_csv(
        folder / "section_evidence.csv", index=False)
    pd.DataFrame(section_profile, columns=["start", "end", "kind", "seconds", "length",
                                          "speed", "share", "condition"]).to_csv(
        folder / "target_sections.csv", index=False)
    # Preserve legacy CSV headers while section analysis stays disabled.
    # Session timing coverage remains useful independently of section telemetry.
    cohort_rows, rejection_rows, session_coverage = [], [], []
    diagnostic_sessions = [(int(past["RoundNumber"]), past["Location"], all_data.get(int(past["RoundNumber"]), {}))
                           for past in usable_events]
    diagnostic_sessions.append((int(event["RoundNumber"]), event["Location"], current))
    for rnd, location, sessions in diagnostic_sessions:
        for code, data in sessions.items():
            origin = {"year": args.year, "round": rnd, "location": location, "session": code}
            audit = data.get('lap_quality_audit', [])
            session_coverage.append({**origin, "lap_data_loaded": data.get("lap_data_loaded", False),
                                     "raw_laps": len(audit),
                                     "accepted_laps": sum(r['accepted'] for r in audit),
                                     "unverified_laps": sum(r.get('quality_state') == 'unverified' for r in audit),
                                     "usable_short_drivers": sum(np.isfinite(influence.pace_score(d['driver'], data, ('short',))) for d in data['drivers']),
                                     "usable_long_drivers": sum(np.isfinite(influence.pace_score(d['driver'], data, ('long',))) for d in data['drivers']),
                                     "section_status": "disabled",
                                     "pace_summary_version": data.get("pace_summary_version", 1)})
    pd.DataFrame(session_coverage).to_csv(folder / 'data_coverage.csv', index=False)
    cohort_columns = ["year", "round", "location", "session", "reference_driver", "reference_lap",
                      "driver", "section", "kind", "start", "end", "compound", "fresh",
                      "age_band", "phase", "condition", "peer_drivers", "drivers", "laps",
                      "section_times", "driver_median_seconds", "cohort_median_seconds", "gap_pct"]
    pd.DataFrame(cohort_rows, columns=cohort_columns).to_csv(folder / "section_cohorts.csv", index=False)
    pd.DataFrame(rejection_rows, columns=["year", "round", "location", "session", "driver", "lap", "reason"]).to_csv(
        folder / "section_rejections.csv", index=False)
    metadata = {"driver_explanations": dict(active=True,schema=1,scope='factual evidence and score trace'), "target": args.session, "event": event["EventName"], "as_of": now.isoformat(),
                "year": args.year, "round": int(event['RoundNumber']),
                "target_start_utc": target_start.isoformat(),
                "target_end_utc": (event.get(target + '_openf1') or {}).get('date_end'),
                "forecast_method": 'early_season_evidence' if early else 'native_xgboost',
                "training_examples_used": 0 if early else len(frame),
                "training_reuse": {k: _FIT_CACHE.get()[k] for k in ('hits', 'misses')},
                "backtest_count": len(tests),
                "backtest_eligible_counts": {k: sum(bool(t.get(k)) for t in tests) for k in ('winner_eligible','top3_eligible','ranking_eligible')},
                "uncertainty_basis": 'uncalibrated fixed assumption' if early else 'earlier chronological residuals; uncalibrated',
                "used_sessions": list(current), "roster_source": roster_source,
                "roster_selection": roster_audit,
                "prediction_drivers": names, "practice_only_drivers": practice_only,
                "weather": "diagnostic observations/scenarios only; not an active model input; no forecast API",
                "manual_weather": {"air_temp": args.air_temp, "wet": args.wet},
                "grid_source": grid_record['source'] if grid_record else "qualifying order when available",
                "grid_details": grid_audit,
                "sigma_normalized_positions": sigma, "simulations": args.simulations,
                "simulation_uncertainty": uncertainty,
                "backtest_maximum_weekends": BACKTEST_WEEKENDS,
                "validation_comparison": {
                    "common_rounds": comparison_summary(comparisons, target)[0],
                    "common_rounds_by_metric": metric_comparison_summary(comparisons, target)[0],
                    "scope": "native-model chronological checks; early evidence forecasts are scored separately",
                    "model_order": "score order (expected mean-position order under shared simulation noise)",
                    "grid_basis": "historical OpenF1 grid when qualifying is available; current published revisions; no qualifying fallback for a missing benchmark grid",
                    "missing_baseline": "exclude the weekend from every method for the affected metric; retain full model backtest report",
                    "ties": "integer published-position scoring; driver code breaks tied score order"},
                "output_policy": {
                    "order": "analytic expected position under recorded noise law/covariance, then model score, then driver code",
                    "close_call_ahead_pct_range": [CLOSE_CALL_MIN_PCT, CLOSE_CALL_MAX_PCT],
                    "close_call": "Race/Sprint lower row only; fraction of the same simulations where this driver finishes ahead of the adjacent driver above",
                    "simulation_details": "sampled first/top-three shares, model scores, analytic means and sampled adjacent comparisons saved separately"},
                "uncertainty_maximum_weekends": UNCERTAINTY_WEEKENDS,
                "model_features": columns,
                "qualifying_practice_diagnostics": influence.qualifying_diagnostic_policy(
                    active=columns == influence.QUALIFYING_PRACTICE_MODEL_COLUMNS) if target in {"Q", "SQ"} else None,
                "sprint_qualifying_policy": influence.sprint_qualifying_policy(active=sq_model, trained=not early),
                "active_learned_share": (0. if early else influence.SPRINT_QUALIFYING_LEARNED_SHARE
                                         if sq_model else influence.LEARNED_SHARE),
                "qualifying_front": front_policy,
                "sprint_specialist": sprint_policy,
                "race_specialist": race_policy,
                "sprint_calibration": sprint_calibration_policy,
                "recovery": recovery_policy,
                "section_pace_model_inputs": False,
                "session_influence": active_policy,
                "base_prediction_formula": 'influence_anchor (no ML fit)' if early else "(1-learned_share)*influence_anchor + learned_share*clip(native_model_prediction,0,1)",
                "prediction_formula": ('base score; then reorder its top three by the equal normalized mean-rank vote of race_score_model.json and race_long_model.json'
                    if race_active else 'base score; then reorder its top eight with sprint_model.json using the recorded auxiliary blend'
                    if sprint_active else 'base score; then reorder its top five with pole_model.json using the recorded auxiliary blend'
                    if front_model else ('influence_anchor (no ML fit)' if early else '(1-learned_share)*influence_anchor + learned_share*clip(native_model_prediction,0,1)')),
                "uncertainty_score_basis": ('uncalibrated fixed assumption' if early else 'base-model chronological errors; front correction preserves its score multiset') if front_model or sprint_active or race_active else 'model chronological errors',
                "circuit_category_weights": GROUP_WEIGHTS,
                "circuit_category_method": "weighted tag overlap; one result average per weekend; minimum two matching weekends; recency 0.85 per round",
                "circuit_history_window_rounds": influence.HISTORY_WEEKENDS,
                "offline": args.offline,
                "summary_schema": SUMMARY_SCHEMA,
                "processed_session_cache": getattr(store,"processed_stats",None),
                "download_retries": (getattr(schedule_client,'retry_events',[])+getattr(store.client,'retry_events',[])
                    +getattr(entry_store,'retry_events',[])+grid_retry_events),
                "data_provider": "OpenF1; no FastF1 runtime or timing-cache dependency",
                "lap_quality": "derived OpenF1 checks, not an official IsAccurate flag; see lap_quality.csv",
                "unavailable_sessions": store.unavailable,
                "source_warnings": store.warnings,
                "session_data_coverage": session_coverage,
                "data_coverage": coverage,
                "section_analysis": {"enabled": False,
                    "physical_alignment_validated": False,
                    "status": "disabled; legacy diagnostic evidence ignored"},
                "tracks": tracks, "upgrades": "not separately measured or modelled",
                "historical_data": "current published revisions, not archived as-of snapshots"}
    if sprint_calibration_policy['active']:
        metadata['prediction_formula'] += '; then bounded earlier-weekend GP residual adjustment'
        metadata['validation_comparison']['scope'] += '; Sprint checks exclude the final residual calibration'
    (folder/'driver_evidence.json').write_text(json.dumps(driver_evidence(current,drivers),indent=2,allow_nan=False),encoding='utf-8')
    source_manifest = dict(provider='OpenF1',
        archive_root=str(store.client.root),
        cache_recoveries=schedule_client.cache_events + store.client.cache_events,
        interpretation='Observed download snapshots; fetched_unix is not the original publication time.',
        responses=list(store.client.provenance.values()))
    openf1_data.save(folder / 'source_manifest.json', source_manifest)
    metadata['source_manifest'] = 'source_manifest.json'
    (folder / "run_info.json").write_text(json.dumps(json_safe(metadata), indent=2), encoding="utf-8")
    print("\nPrediction ordered by expected mean position. Shares are experimental, not calibrated probabilities.")
    if target in RACE_TYPES:
        print('Close calls: the named row driver beats the driver above in 45–55% of simulations.')
    print_prediction_table(output)
    print(f"Saved: {folder}")
    frozen = forecast_validation.freeze(folder, ROOT)
    print(f'Forecast copy saved: {frozen}')
    if getattr(args,'explain',None):show_driver_explanations(frozen,args.explain)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--explain', action='append', metavar='DRIVER', help='Optional driver evidence view; repeat codes or use all')
    parser.add_argument('--explain-forecast', type=Path, help='Inspect an immutable saved forecast offline; requires --explain')
    parser.add_argument("--year", type=int, default=2026)
    parser.add_argument("--race")
    parser.add_argument("--session", choices=MODES, default="race")
    parser.add_argument("--list-races", action="store_true")
    parser.add_argument('--score-forecast', type=Path, help='Score a saved forecast copy; requires --actual-results CSV')
    parser.add_argument('--actual-results', type=Path, help='CSV: year,round,session,driver,position')
    parser.add_argument("--tracks", type=Path, default=ROOT / "tracks.csv")
    parser.add_argument("--roster", type=Path, help="Optional verified driver,team,name CSV")
    parser.add_argument("--grid", type=Path, help="Optional full driver,grid CSV after qualifying, for grid penalties")
    parser.add_argument("--grid-source", choices=['auto', 'qualifying'], default='auto',
                        help="Auto: dated FIA/F1/OpenF1 grids; qualifying: explicitly use Q/SQ order")
    parser.add_argument("--refresh", action="store_true", help="Refresh OpenF1 and local summary caches")
    parser.add_argument("--rebuild-summaries", action="store_true",
                        help="Recalculate compact summaries, reusing raw OpenF1 caches; combine with --offline to forbid downloads")
    parser.add_argument("--offline", action="store_true", help="Use cached OpenF1 data only; do not make network requests")
    parser.add_argument("--as-of", help="Historical replay cutoff, e.g. 2026-09-25T06:00:00Z")
    parser.add_argument("--simulations", type=int, default=25_000)
    parser.add_argument("--air-temp", type=float, help="Record temperature scenario in Celsius; diagnostic only, no score effect")
    parser.add_argument("--wet", type=int, choices=[0, 1], help="Record dry/wet scenario; diagnostic only, no score effect")
    args = parser.parse_args()
    if (args.explain or args.explain_forecast) and (args.score_forecast or args.actual_results or args.list_races):
        parser.error('Driver explanations cannot be combined with result scoring or --list-races.')
    if args.explain_forecast:
        if not args.explain:parser.error('--explain-forecast requires --explain DRIVER or all.')
        if args.year!=2026 or args.session!='race' or args.grid_source!='auto' or args.tracks!=ROOT/'tracks.csv' or args.race or args.as_of or args.refresh or args.roster or args.grid or args.rebuild_summaries or args.air_temp is not None or args.wet is not None or args.simulations!=25000:
            parser.error('Saved explanations inspect recorded evidence; omit prediction-changing flags.')
        try:show_driver_explanations(args.explain_forecast,args.explain)
        except (ValueError,OSError,KeyError) as exc:raise SystemExit('Explanation stopped: '+str(exc)) from exc
        return
    if args.score_forecast or args.actual_results:
        if not (args.score_forecast and args.actual_results):
            parser.error('--score-forecast and --actual-results must be used together.')
        try:
            result, path = forecast_validation.score(args.score_forecast, args.actual_results)
        except (ValueError, OSError, KeyError) as exc:
            raise SystemExit(f'Scoring stopped: {exc}') from exc
        print(f"{result['event']} / {result['session']}: {result['timing']}")
        outcome = 'correct' if result['correct'] else 'missed'
        print(f"First pick: {result['pick']}; actual: {result['actual']} ({outcome}).")
        if result['top3_eligible']:
            print(f"Top-three drivers found: {result['top3_hits']}/3.")
        else:
            print('Top-three comparison unavailable: published top-three positions are incomplete.')
        if result['ranking_eligible']:
            print(f"Average places out: {result['mean_rank_error']:.2f}.")
        else:
            print('Full ranking not compared: driver fields or published positions are incomplete.')
            print('Missing forecast drivers: ' + (', '.join(result['missing_forecast_drivers']) or 'none'))
            print('Missing actual-result drivers: ' + (', '.join(result['missing_actual_drivers']) or 'none'))
        probability = result['probability_scores']
        if probability['available']:
            print(f"Actual winner's saved first-place share: {100*probability['actual_winner_share']:.2f}%.")
            print(f"Winner probability error (Brier; lower is better): {probability['winner_brier_sum']:.3f}; "
                  f"equal-share baseline {probability['uniform_winner_brier_sum']:.3f}.")
            if probability['top3_eligible']:
                print(f"Top-three probability error (Brier; lower is better): {probability['top3_brier_sum']:.3f}; "
                      f"equal-share baseline {probability['uniform_top3_brier_sum']:.3f}.")
        else:
            print('Probability comparison unavailable: ' + probability['reason'])
        print(f'Validation saved: {path}')
        return
    if args.offline and args.refresh:
        parser.error("--offline cannot be combined with --refresh.")
    if not args.list_races and not args.race:
        parser.error("Supply --race Singapore or --list-races.")
    if not 100 <= args.simulations <= 1_000_000:
        parser.error("Use between 100 and 1000000 simulations.")
    try:
        run(args)
    except (ValueError, KeyError, FileNotFoundError, openf1_data.requests.RequestException) as exc:
        raise SystemExit(f"Stopped: {exc}") from exc


if __name__ == "__main__":
    main()
