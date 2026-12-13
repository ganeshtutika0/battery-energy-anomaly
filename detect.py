"""Anomaly detection for energy consumption, three methods side by side.

1. baseline   - regression model of expected kWh from output and temperature, fitted on a normal
                period (the "energy baseline"); flags intervals far above the expected value
2. rolling    - flags values far above the rolling mean of the last 24 hours (simple statistics)
3. iforest    - Isolation Forest (machine learning) on kWh, output, temperature and time of day

Every method returns a True/False flag per interval. evaluate() compares the flags with the
faults that were placed in the example data.
"""
import sqlite3

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

import etl

BASELINE_END = "2026-09-16 00:00:00"   # the first nine days are used as the normal period
SIGMA = 3                              # flag residuals above 3 robust standard deviations
MIN_RUN = 2                            # at least two intervals in a row
ROLLING_WINDOW = 96                    # 24 hours of 15-minute values

METHODS = {"baseline": "Baseline model", "rolling": "Rolling statistics", "iforest": "Isolation Forest"}


def load_measurements(db=etl.DB_FILE):
    with sqlite3.connect(db) as con:
        df = pd.read_sql_query("SELECT * FROM measurements ORDER BY area, ts", con, parse_dates=["ts"])
        events = pd.read_sql_query("SELECT * FROM events", con, parse_dates=["start", "end"])
    return df, events


def _require_run(flag, min_run=MIN_RUN):
    """Keep only flags that last at least min_run intervals in a row."""
    flag = flag.fillna(False).astype(bool)
    run_id = (flag != flag.shift()).cumsum()
    length = flag.groupby(run_id).transform("sum")
    return flag & (length >= min_run)


def expected_baseline(df, baseline_end=BASELINE_END):
    """Add the columns expected and residual (actual minus expected kWh) and the baseline noise level."""
    out = []
    for area, g in df.groupby("area"):
        g = g.copy()
        train = g[(g["ts"] < pd.Timestamp(baseline_end)) & g["kwh"].notna()]
        model = LinearRegression().fit(train[["output", "temp"]], train["kwh"])
        g["expected"] = model.predict(g[["output", "temp"]])
        g["residual"] = g["kwh"] - g["expected"]
        base_resid = g.loc[train.index, "residual"]
        g["noise"] = 1.4826 * np.median(np.abs(base_resid - np.median(base_resid)))
        out.append(g)
    return pd.concat(out)


def detect_baseline(df, baseline_end=BASELINE_END, sigma=SIGMA):
    df = expected_baseline(df, baseline_end)
    df["flag_baseline"] = False
    for area, g in df.groupby("area"):
        raw = g["residual"] > sigma * g["noise"]
        df.loc[g.index, "flag_baseline"] = _require_run(raw).values
    return df


def detect_rolling(df, window=ROLLING_WINDOW, sigma=SIGMA):
    df = df.copy()
    df["flag_rolling"] = False
    for area, g in df.groupby("area"):
        past = g["kwh"].shift(1)
        mean = past.rolling(window, min_periods=window // 2).mean()
        std = past.rolling(window, min_periods=window // 2).std()
        raw = g["kwh"] > mean + sigma * std
        df.loc[g.index, "flag_rolling"] = _require_run(raw).values
    return df


def detect_iforest(df, contamination=0.02, seed=0):
    df = df.copy()
    df["flag_iforest"] = False
    for area, g in df.groupby("area"):
        g = g.dropna(subset=["kwh", "output", "temp"])
        hour = g["ts"].dt.hour + g["ts"].dt.minute / 60
        features = pd.DataFrame({
            "kwh": g["kwh"], "output": g["output"], "temp": g["temp"],
            "hour_sin": np.sin(2 * np.pi * hour / 24), "hour_cos": np.cos(2 * np.pi * hour / 24),
            "running": g["running"],
        })
        scaled = StandardScaler().fit_transform(features)
        model = IsolationForest(contamination=contamination, random_state=seed).fit(scaled)
        df.loc[g.index, "flag_iforest"] = model.predict(scaled) == -1
    return df


def run_all(df, baseline_end=BASELINE_END):
    df = detect_baseline(df, baseline_end)
    df = detect_rolling(df)
    return detect_iforest(df)


def add_event_labels(df, events):
    df = df.copy()
    df["is_event"] = False
    for ev in events.itertuples():
        in_window = (df["area"] == ev.area) & (df["ts"] >= ev.start) & (df["ts"] < ev.end)
        df.loc[in_window, "is_event"] = True
    return df


def evaluate(df, events, min_coverage=0.25):
    """Precision, recall and F1 per interval, and how many faults each method found."""
    df = add_event_labels(df[df["kwh"].notna()], events)
    rows = []
    for key, name in METHODS.items():
        flag = df[f"flag_{key}"]
        tp = int((flag & df["is_event"]).sum())
        fp = int((flag & ~df["is_event"]).sum())
        fn = int((~flag & df["is_event"]).sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        found = 0
        for ev in events.itertuples():
            window = (df["area"] == ev.area) & (df["ts"] >= ev.start) & (df["ts"] < ev.end)
            if window.any() and flag[window].mean() >= min_coverage:
                found += 1
        rows.append({"method": name, "precision": precision, "recall": recall, "f1": f1,
                     "false_alarm_intervals": fp, "faults_found": found, "faults_total": len(events)})
    return pd.DataFrame(rows)


def energy_kpis(df):
    """Energy use per output unit by week (only intervals where the line runs)."""
    run = df[(df["running"] == 1) & df["kwh"].notna() & (df["output"] > 0)].copy()
    run["week"] = run["ts"] - pd.to_timedelta(run["ts"].dt.weekday, unit="D")
    run["week"] = run["week"].dt.normalize()
    weekly = run.groupby("week").agg(kwh=("kwh", "sum"), output=("output", "sum")).reset_index()
    weekly["kwh_per_output"] = weekly["kwh"] / weekly["output"]
    return weekly
