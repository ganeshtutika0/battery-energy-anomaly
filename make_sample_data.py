"""Creates example export files for a battery cell production line (six weeks, 15-minute values).

  data/energy_meters.csv    - energy meter export (German format: ; separator, comma decimals)
  data/process_data.csv     - process export (ISO timestamps): output per interval and outdoor temperature
  data/known_events.csv     - the faults that were placed in the example data (used to check the detectors)

The values are generated example data with a fixed seed. They are not measurements from a real plant.
Run:  python make_sample_data.py
"""
import csv

import numpy as np
import pandas as pd

rng = np.random.default_rng(2026)

idx = pd.date_range("2026-09-07 00:00", "2026-10-18 23:45", freq="15min")
dow = idx.dayofweek.to_numpy()
minute_of_week = dow * 1440 + idx.hour.to_numpy() * 60 + idx.minute.to_numpy()
hour = idx.hour.to_numpy() + idx.minute.to_numpy() / 60

# production runs Monday 06:00 to Saturday 06:00 in three shifts, with a maintenance stop on Wednesday
running = (minute_of_week >= 6 * 60) & (minute_of_week < 5 * 1440 + 6 * 60)
running &= ~((dow == 2) & (hour >= 13) & (hour < 14))
shift = np.where((hour >= 6) & (hour < 14), 1.0, np.where((hour >= 14) & (hour < 22), 0.95, 0.85))
line_output = running * 20 * shift * rng.normal(1, 0.04, len(idx))

# outdoor temperature: daily cycle, getting colder over the six weeks
days = np.arange(len(idx)) / 96
temp = 16 - 0.15 * days + 5 * np.sin(2 * np.pi * (hour - 9) / 24) + rng.normal(0, 0.6, len(idx))

# area: (idle kWh per 15 min, kWh per output unit, kWh per degree above 10 C, share of line output)
AREAS = {
    "Mixing": (4.0, 0.45, 0.0, 0.8),
    "Coating_Drying": (38.0, 2.6, 0.25, 1.0),
    "Calendering": (11.0, 0.9, 0.0, 1.0),
    "Cell_Assembly": (18.0, 1.1, 0.0, 0.9),
    "Dry_Room": (52.0, 0.25, 1.1, 1.0),
}

# faults placed in the data: id, area, start, end, kind, factor on kWh
EVENTS = [
    (1, "Coating_Drying", "2026-09-16 10:00", "2026-09-16 18:00", "Drying oven control fault, +40% energy", 1.40),
    (2, "Dry_Room", "2026-09-23 02:00", "2026-09-23 07:00", "Dry room door or air handling fault, +30% energy", 1.30),
    (3, "Calendering", "2026-09-29 22:00", "2026-09-30 04:00", "Machine runs empty, no output but production-level energy", None),
    (4, "Mixing", "2026-10-06 00:00", "2026-10-09 00:00", "Compressed air leak, +18% energy", 1.18),
    (5, "Cell_Assembly", "2026-10-08 14:00", "2026-10-08 15:00", "Short energy peak, +60% energy", 1.60),
    (6, "Coating_Drying", "2026-10-13 01:00", "2026-10-13 05:00", "Drying oven left on high setting at night, +25% energy", 1.25),
]

energy, process = [], []
for area, (idle, per_unit, temp_coef, share) in AREAS.items():
    output = line_output * share
    kwh = (idle + per_unit * output + temp_coef * (temp - 10)) * rng.normal(1, 0.03, len(idx))
    recorded_output = output.copy()
    for _, ev_area, start, end, _, factor in EVENTS:
        if ev_area != area:
            continue
        window = (idx >= pd.Timestamp(start)) & (idx < pd.Timestamp(end))
        if factor is not None:
            kwh[window] *= factor
        else:
            recorded_output[window] = 0.0          # the line reports no output, the machine still draws power
    energy.append(pd.DataFrame({"ts": idx, "area": area, "kwh": kwh}))
    process.append(pd.DataFrame({"ts": idx, "area": area, "output": recorded_output, "temp": temp}))

energy = pd.concat(energy, ignore_index=True)
process = pd.concat(process, ignore_index=True)

# ---- typical export problems ----
n = len(energy)
drop = set(rng.choice(n, size=int(n * 0.004), replace=False))              # single missing values
start = int(energy.index[(energy["area"] == "Mixing") & (energy["ts"] == "2026-10-01 10:00")][0])
drop |= set(range(start, start + 24))                                      # six hours missing for one meter
start = int(energy.index[(energy["area"] == "Dry_Room") & (energy["ts"] == "2026-09-30 15:00")][0])
drop |= set(range(start, start + 3))                                       # three missing values in a row
energy = energy.drop(index=list(drop)).reset_index(drop=True)

bad = rng.choice(len(energy), size=6, replace=False)
energy.loc[bad[:3], "kwh"] = -rng.uniform(1, 5, 3)                         # meter reset, negative values
energy.loc[bad[3:], "kwh"] = energy.loc[bad[3:], "kwh"] * 60               # reading error, absurd peak
duplicates = energy.sample(24, random_state=1)
energy = pd.concat([energy, duplicates], ignore_index=True).sample(frac=1, random_state=3).reset_index(drop=True)

with open("data/energy_meters.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f, delimiter=";")
    w.writerow(["Zeitstempel", "Messstelle", "Energie_kWh"])
    for ts, area, kwh in energy.itertuples(index=False):
        w.writerow([ts.strftime("%d.%m.%Y %H:%M"), area, f"{kwh:.2f}".replace(".", ",")])

process.assign(ts=process["ts"].dt.strftime("%Y-%m-%dT%H:%M:%S")).round(2) \
    .rename(columns={"ts": "timestamp", "temp": "outdoor_temp_c"}) \
    .to_csv("data/process_data.csv", index=False)

pd.DataFrame(EVENTS, columns=["event_id", "area", "start", "end", "description", "factor"]) \
    .drop(columns="factor").to_csv("data/known_events.csv", index=False)

print(len(energy), "energy rows,", len(process), "process rows,", len(EVENTS), "events")
