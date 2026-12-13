"""Streamlit dashboard: unusual energy consumption in battery cell production (example data)."""
import altair as alt
import pandas as pd
import streamlit as st

import detect
import etl

st.set_page_config(page_title="Energy anomaly detection", layout="wide")

if not etl.DB_FILE.exists():
    etl.run()


@st.cache_data
def get_results():
    df, events = detect.load_measurements()
    df = detect.run_all(df)
    with etl.sqlite3.connect(etl.DB_FILE) as con:
        quality = pd.read_sql_query("SELECT * FROM data_quality", con)
    return df, events, quality


df, events, quality = get_results()

st.title("Energy anomaly detection in battery cell production")
st.caption("Meter and process data of a production line, 15-minute values. Generated example data.")

with st.sidebar:
    st.header("Settings")
    method_key = st.selectbox("Detection method", list(detect.METHODS),
                              format_func=detect.METHODS.get)
    areas = sorted(df["area"].unique())
    area = st.selectbox("Production area", areas, index=areas.index("Coating_Drying"))
    price = st.number_input("Energy price (EUR per kWh)", 0.05, 1.0, 0.20, 0.01)

flag_col = f"flag_{method_key}"

tab_overview, tab_series, tab_methods, tab_quality, tab_defs = st.tabs(
    ["Overview", "Time series", "Method comparison", "Data quality", "Definitions"])

with tab_overview:
    total = df["kwh"].sum()
    excess = df.loc[df["flag_baseline"], "residual"].sum()
    kpis = detect.energy_kpis(df)
    first, last = kpis.iloc[0]["kwh_per_output"], kpis.iloc[-1]["kwh_per_output"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Energy in the period", f"{total / 1000:,.0f} MWh")
    c2.metric("Energy per output unit", f"{kpis['kwh'].sum() / kpis['output'].sum():.2f} kWh",
              f"{(last / first - 1) * 100:+.1f}% first to last week", delta_color="off")
    c3.metric("Excess energy in flagged periods", f"{excess:,.0f} kWh")
    c4.metric("Cost of the excess energy", f"{excess * price:,.0f} EUR")
    st.caption("Excess energy = measured minus expected kWh in the intervals the baseline model flags.")

    left, right = st.columns(2)
    with left:
        st.subheader("Energy per output unit by week (kWh)")
        st.bar_chart(kpis.assign(week=kpis["week"].dt.strftime("%d.%m.")).set_index("week")["kwh_per_output"])
    with right:
        st.subheader("Excess energy by area (kWh)")
        by_area = df[df["flag_baseline"]].groupby("area")["residual"].sum().reindex(areas, fill_value=0)
        st.bar_chart(by_area)

    st.subheader("Faults placed in the example data")
    st.dataframe(events, hide_index=True, width="stretch")

with tab_series:
    g = df[df["area"] == area]
    lo, hi = g["ts"].min().date(), g["ts"].max().date()
    period = st.slider("Period", lo, hi, (lo, hi))
    g = g[(g["ts"].dt.date >= period[0]) & (g["ts"].dt.date <= period[1])]
    base = alt.Chart(g).encode(x=alt.X("ts:T", title=None))
    line = base.mark_line(color="#1f77b4", strokeWidth=1).encode(
        y=alt.Y("kwh:Q", title="kWh per 15 min"))
    expected = base.mark_line(color="#888888", strokeDash=[4, 3], strokeWidth=1).encode(y="expected:Q")
    points = base.transform_filter(alt.datum[flag_col] == True).mark_point(  # noqa: E712
        color="#d62728", size=18).encode(y="kwh:Q")
    st.altair_chart((line + expected + points).properties(height=380), width="stretch")
    st.caption(f"Blue: measured. Grey dashed: expected from the baseline model. "
               f"Red: flagged by {detect.METHODS[method_key]}.")
    shown = g[g[flag_col]][["ts", "kwh", "expected", "output", "temp"]].round(1)
    st.write(f"{len(shown)} flagged intervals in this period")
    st.dataframe(shown, hide_index=True, width="stretch")

with tab_methods:
    result = detect.evaluate(df, events)
    st.write("The three methods were checked against the faults placed in the example data. "
             "Interval level: precision, recall and F1. Fault level: a fault counts as found when "
             "at least a quarter of its time window is flagged.")
    st.dataframe(result.style.format({"precision": "{:.2f}", "recall": "{:.2f}", "f1": "{:.2f}"}),
                 hide_index=True, width="stretch")
    long = result.melt(id_vars="method", value_vars=["precision", "recall", "f1"], var_name="metric")
    st.altair_chart(alt.Chart(long).mark_bar().encode(
        x=alt.X("method:N", title=None, axis=alt.Axis(labelAngle=0)),
        xOffset="metric:N",
        y=alt.Y("value:Q", title="score", scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("metric:N", title=None)).properties(height=300), width="stretch")
    st.info("The example data were generated with a linear link between output and energy, which "
            "favours the baseline model. On real plant data the differences will be smaller and the "
            "comparison has to be repeated.")

with tab_quality:
    labels = {
        "energy_rows_in": "Rows in the energy meter export",
        "process_rows_in": "Rows in the process export",
        "duplicates_removed": "Duplicate meter readings removed",
        "negative_readings": "Negative readings (meter reset) set to missing",
        "reading_errors_removed": "Absurd peaks (reading errors) set to missing",
        "missing_intervals": "15-minute values missing in the export",
        "gaps_filled_by_interpolation": "Short gaps (up to 1 hour) filled by interpolation",
        "intervals_left_empty": "Values left empty (long gap), ignored by the detectors",
        "intervals_without_process_data": "Intervals without process data",
        "rows_loaded": "Rows loaded into the database",
    }
    st.dataframe(quality.assign(check=quality["check_name"].map(labels))[["check", "value"]],
                 hide_index=True, width="stretch")

with tab_defs:
    st.markdown("""
**Energy baseline.** A regression model of the expected kWh from production output and outdoor
temperature, fitted on a normal period (the first nine days). The idea follows the energy baseline
and energy performance indicators of ISO 50001.

**Energy per output unit** = kWh / output units, only for intervals where the line runs.

**Residual** = measured kWh minus expected kWh. The baseline method flags a residual above three
robust standard deviations of the normal period, lasting at least two intervals in a row.

**Rolling statistics** flag values above the mean of the last 24 hours plus three standard deviations.

**Isolation Forest** is an unsupervised machine learning method. It isolates unusual combinations of
kWh, output, temperature and time of day. About 2% of the intervals are expected to be unusual.
""")
