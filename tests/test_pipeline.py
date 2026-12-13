import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import detect  # noqa: E402
import etl  # noqa: E402


def make_energy(rows):
    return pd.DataFrame(rows, columns=["ts", "area", "kwh"]).assign(ts=lambda d: pd.to_datetime(d["ts"]))


def test_clean_handles_duplicates_negative_spikes_and_gaps():
    ts = pd.date_range("2026-09-07 00:00", periods=12, freq="15min")
    kwh = [10.0] * 12
    kwh[3] = -4.0          # meter reset
    kwh[6] = 900.0         # reading error
    energy = make_energy([(t, "A", v) for t, v in zip(ts, kwh)])
    energy = pd.concat([energy, energy.iloc[[0]]])                 # duplicate
    energy = energy.drop(index=energy.index[9])                    # drop a value (index 9 of original)
    process = pd.DataFrame({"ts": ts, "area": "A", "output": 5.0, "temp": 10.0})
    data, log = etl.clean(energy, process.copy())
    assert log["duplicates_removed"] == 1
    assert log["negative_readings"] == 1
    assert log["reading_errors_removed"] == 1
    assert len(data) == 12
    assert data["kwh"].notna().all()                 # short gaps are filled
    assert data.loc[data["filled"] == 1].shape[0] >= 3


def test_long_gap_is_not_filled():
    ts = pd.date_range("2026-09-07 00:00", periods=20, freq="15min")
    energy = make_energy([(t, "A", 10.0) for t in ts[:5]] + [(t, "A", 10.0) for t in ts[15:]])
    process = pd.DataFrame({"ts": ts, "area": "A", "output": 5.0, "temp": 10.0})
    data, log = etl.clean(energy, process)
    assert log["intervals_left_empty"] == 10
    assert data["kwh"].isna().sum() == 10


def synthetic(fault=True):
    rng = np.random.default_rng(1)
    ts = pd.date_range("2026-09-07", periods=96 * 14, freq="15min")
    output = rng.uniform(5, 20, len(ts))
    temp = rng.normal(12, 2, len(ts))
    kwh = 10 + 2 * output + 0.5 * temp + rng.normal(0, 0.5, len(ts))
    if fault:
        kwh[900:912] *= 1.5
    return pd.DataFrame({"ts": ts, "area": "A", "kwh": kwh, "output": output, "temp": temp,
                         "running": 1, "filled": 0})


def test_baseline_flags_fault_and_not_normal_data():
    result = detect.detect_baseline(synthetic(fault=True), baseline_end="2026-09-12")
    flagged = result.index[result["flag_baseline"]]
    assert 900 <= flagged.min() and flagged.max() < 912
    assert len(flagged) >= 8
    clean = detect.detect_baseline(synthetic(fault=False), baseline_end="2026-09-12")
    assert clean["flag_baseline"].sum() <= 2


def test_evaluate_perfect_detector():
    df = synthetic(fault=True)
    events = pd.DataFrame({"event_id": [1], "area": ["A"], "description": ["x"],
                           "start": [df.loc[900, "ts"]], "end": [df.loc[912, "ts"]]})
    labelled = detect.add_event_labels(df, events)
    for key in detect.METHODS:
        df[f"flag_{key}"] = labelled["is_event"]
    result = detect.evaluate(df, events)
    assert (result["precision"] == 1).all() and (result["recall"] == 1).all()
    assert (result["faults_found"] == 1).all()


def test_require_run_ignores_single_spikes():
    flag = pd.Series([False, True, False, True, True, False])
    assert detect._require_run(flag).tolist() == [False, False, False, True, True, False]
