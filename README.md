# Energy anomaly detection in battery cell production

A small data project on **data-based energy efficiency**: find unusual energy consumption in the
production of battery cells, compare simple and modern methods, and estimate how much energy the
unusual periods cost.

The project reads two raw exports, cleans and joins them (ETL), stores them in SQLite, detects
anomalies with three methods and shows the results in a Streamlit web app.

![Overview](screenshots/overview.png)

![Time series](screenshots/time_series.png)

## The problem

Battery cell production uses a lot of energy, especially in drying and in the dry room. Energy
management (for example according to ISO 50001) needs the consumption to be measured, monitored and
compared with what is expected. Faults such as an oven left on a high setting, a leak in the
compressed air system or a machine running empty are not visible in the monthly total, but they cost
energy every hour.

Typical data problems make this harder: meter exports in German format, duplicate rows, meter
resets, absurd readings and missing values, and energy data that has to be read together with process
data (output, temperature).

## What the project does

1. `make_sample_data.py` creates example exports for five production areas (mixing, coating and
   drying, calendering, cell assembly, dry room): six weeks of 15-minute values, plus six faults
   placed in the data so that the detectors can be checked.
2. `etl.py` reads the energy meter export and the process export, cleans them, joins them and loads
   them into SQLite (`energy.db`).
3. `detect.py` contains three anomaly detection methods and the evaluation against the known faults.
4. `app.py` is a Streamlit dashboard with five tabs: Overview, Time series, Method comparison, Data
   quality, Definitions.

## Cleaning steps (in `etl.py`)

| Problem | What the ETL does |
|---|---|
| German format (`;`, decimal comma, `dd.mm.yyyy`) | converts to real numbers and timestamps |
| Duplicate meter readings | removes them |
| Negative readings (meter reset) | sets them to missing |
| Absurd peaks (more than 8 times the median of the meter) | sets them to missing as reading errors |
| Missing 15-minute values | builds a complete 15-minute grid per area |
| Short gaps (up to one hour) | fills them by interpolation and marks them as filled |
| Long gaps | leaves them empty, the detectors ignore them |
| Energy and process data in two files | joins them per area and time |

All counts are stored in the table `data_quality` and shown in the app.

## Methods

| Method | Idea |
|---|---|
| Baseline model | Regression of the expected kWh from output and outdoor temperature, fitted on a normal period (the energy baseline). Flags intervals with a residual above three robust standard deviations, at least two in a row. |
| Rolling statistics | Flags values above the mean of the last 24 hours plus three standard deviations. |
| Isolation Forest | Unsupervised machine learning on kWh, output, temperature and time of day. |

**Energy KPI:** energy per output unit (kWh), by week, only for intervals where the line runs.
**Excess energy:** measured minus expected kWh in the intervals flagged by the baseline model.

## Results on the example data

| Method | Precision | Recall | F1 | False alarm intervals | Faults found |
|---|---|---|---|---|---|
| Baseline model | 0.99 | 0.99 | 0.99 | 2 | 6 of 6 |
| Rolling statistics | 0.07 | 0.04 | 0.05 | 203 | 2 of 6 |
| Isolation Forest | 0.23 | 0.24 | 0.24 | 311 | 5 of 6 |

The baseline model finds all six faults. The flagged periods contain about 2,700 kWh of excess
energy, about 550 EUR at 0.20 EUR per kWh. Rolling statistics fail because the energy use follows
a strong shift and weekend pattern, so start-ups look like anomalies and long faults get absorbed
into the rolling mean. Isolation Forest finds most faults but raises many false alarms, because it
does not know that more output means more energy.

## Limits (please read)

- The data is **generated example data**, not measurements from a real plant.
- The example data was generated with a linear link between output and energy. This favours the
  baseline model, so the strong result above would be smaller on real data. The comparison is meant
  to show the method, not to prove that one method is better.
- ISO 50001 is only used as a guide for the ideas of an energy baseline and energy performance
  indicators. The project is not an ISO 50001 implementation.
- Time series foundation models are not included. A natural next step is to add a pre-trained
  time series model as a fourth method and compare it with the same evaluation.

## Run it

```
python -m venv .venv
.venv\Scripts\activate          (Windows)
pip install -r requirements.txt
python make_sample_data.py
python etl.py
streamlit run app.py
```

Tests: `pytest`
