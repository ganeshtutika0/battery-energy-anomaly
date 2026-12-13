"""ETL: read the energy meter export and the process export, clean them, join them, load into SQLite.

Run:  python etl.py
Result: energy.db with the tables measurements, events and data_quality.
"""
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).parent
ENERGY_FILE = BASE / "data" / "energy_meters.csv"
PROCESS_FILE = BASE / "data" / "process_data.csv"
EVENTS_FILE = BASE / "data" / "known_events.csv"
DB_FILE = BASE / "energy.db"

INTERVAL = "15min"
MAX_FILL = 4          # fill gaps of up to 4 intervals (one hour) by interpolation
SPIKE_FACTOR = 8      # a reading above 8 times the median of the meter is treated as a reading error


# ---------- extract ----------

def read_energy(path=ENERGY_FILE):
    df = pd.read_csv(path, sep=";", dtype=str)
    df = df.rename(columns={"Zeitstempel": "ts", "Messstelle": "area", "Energie_kWh": "kwh"})
    df["ts"] = pd.to_datetime(df["ts"], format="%d.%m.%Y %H:%M")
    df["kwh"] = pd.to_numeric(df["kwh"].str.replace(",", ".", regex=False), errors="coerce")
    return df


def read_process(path=PROCESS_FILE):
    df = pd.read_csv(path)
    df = df.rename(columns={"timestamp": "ts", "outdoor_temp_c": "temp"})
    df["ts"] = pd.to_datetime(df["ts"])
    return df


# ---------- transform ----------

def clean(energy, process):
    log = {"energy_rows_in": len(energy), "process_rows_in": len(process)}

    energy = energy.copy()
    before = len(energy)
    energy = energy.drop_duplicates(subset=["ts", "area"])
    log["duplicates_removed"] = before - len(energy)

    # impossible readings become missing values
    negative = energy["kwh"] < 0
    log["negative_readings"] = int(negative.sum())
    energy.loc[negative, "kwh"] = np.nan
    median = energy.groupby("area")["kwh"].transform("median")
    spikes = energy["kwh"] > SPIKE_FACTOR * median
    log["reading_errors_removed"] = int(spikes.sum())
    energy.loc[spikes, "kwh"] = np.nan

    # one row per area and 15 minutes
    parts, missing_original, filled_total, unfilled_total = [], 0, 0, 0
    for area, group in energy.groupby("area"):
        grid = pd.date_range(group["ts"].min(), group["ts"].max(), freq=INTERVAL)
        series = group.set_index("ts")["kwh"].reindex(grid)
        missing_original += len(grid) - len(group)
        gaps = series.isna()
        run_length = gaps.groupby((gaps != gaps.shift()).cumsum()).transform("sum")
        fillable = gaps & (run_length <= MAX_FILL)          # only short gaps are filled
        interpolated = series.interpolate(method="time", limit_area="inside")
        filled = series.where(~fillable, interpolated)
        was_filled = fillable & filled.notna()
        filled_total += int(was_filled.sum())
        unfilled_total += int(filled.isna().sum())
        parts.append(pd.DataFrame({"ts": grid, "area": area, "kwh": filled.values,
                                   "filled": was_filled.astype(int).values}))
    data = pd.concat(parts, ignore_index=True)
    log["missing_intervals"] = missing_original
    log["gaps_filled_by_interpolation"] = filled_total
    log["intervals_left_empty"] = unfilled_total

    process = process.drop_duplicates(subset=["ts", "area"])
    data = data.merge(process, on=["ts", "area"], how="left")
    log["intervals_without_process_data"] = int(data["output"].isna().sum())
    data["running"] = (data["output"].fillna(0) > 0).astype(int)
    log["rows_loaded"] = len(data)
    return data, log


# ---------- load ----------

def load(data, log, db=DB_FILE, events_file=EVENTS_FILE):
    out = data.copy()
    out["ts"] = out["ts"].dt.strftime("%Y-%m-%d %H:%M:%S")
    events = pd.read_csv(events_file) if Path(events_file).exists() else pd.DataFrame(
        columns=["event_id", "area", "start", "end", "description"])
    with sqlite3.connect(db) as con:
        con.executescript("""
            DROP TABLE IF EXISTS measurements; DROP TABLE IF EXISTS events; DROP TABLE IF EXISTS data_quality;
            CREATE TABLE measurements (ts TEXT, area TEXT, kwh REAL, filled INTEGER, output REAL,
                                       temp REAL, running INTEGER, PRIMARY KEY (ts, area));
            CREATE TABLE events (event_id INTEGER, area TEXT, start TEXT, end TEXT, description TEXT);
            CREATE TABLE data_quality (check_name TEXT, value INTEGER);
        """)
        out[["ts", "area", "kwh", "filled", "output", "temp", "running"]] \
            .to_sql("measurements", con, if_exists="append", index=False)
        events.to_sql("events", con, if_exists="append", index=False)
        pd.DataFrame(list(log.items()), columns=["check_name", "value"]) \
            .to_sql("data_quality", con, if_exists="append", index=False)


def run():
    data, log = clean(read_energy(), read_process())
    load(data, log)
    return log


if __name__ == "__main__":
    for name, value in run().items():
        print(f"{name:34} {value}")
