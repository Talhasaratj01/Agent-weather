import pandas as pd
import plotly.express as px
import streamlit as st

from src import store
from src.config import CITY, HORIZON, TIMEZONE
from src.features import BASE, compass, wind_direction

BLUE = "#2a78d6"
DIVERGING = ["#2a78d6", "#f0efec", "#e34948"]
METRICS = {
    "aqi": ("Air quality index", "US AQI"),
    "temperature": ("Temperature", "°C"),
    "precipitation": ("Precipitation", "mm"),
    "rain": ("Rain probability", "probability"),
    "humidity": ("Humidity", "%"),
    "uv_index": ("UV index", "index"),
    "wind_speed": ("Wind speed", "km/h"),
}

st.set_page_config(page_title=f"{CITY} Weather Agent", layout="wide")


@st.cache_data(ttl=900, show_spinner="Loading from Hopsworks")
def load(name):
    frame = store.read(name)
    for column in frame.select_dtypes("datetime"):
        frame[column] = frame[column].dt.tz_localize("UTC").dt.tz_convert(TIMEZONE)
    return frame


def chart(figure, unit=None):
    figure.update_traces(marker_color=BLUE, selector={"type": "bar"})
    figure.update_traces(marker_color=BLUE, selector={"type": "histogram"})
    figure.update_traces(line={"color": BLUE, "width": 2}, selector={"type": "scatter"})
    figure.update_layout(height=280, margin={"l": 0, "r": 0, "t": 40, "b": 0}, xaxis_title=None, yaxis_title=unit)
    st.plotly_chart(figure, width="stretch")


def forecast_tab():
    ledger = load("forecast_ledger")
    if ledger.empty:
        st.info("No forecast yet. Run the agent graph first.")
        return
    latest = ledger[ledger["forecast_time"] == ledger["forecast_time"].max()]
    wide = latest.pivot(index="target_time", columns="metric", values="forecast")
    wide["direction"] = [compass(angle) for angle in wind_direction(wide["wind_dir_sin"], wide["wind_dir_cos"])]
    prevailing = compass(wind_direction(wide["wind_dir_sin"].mean(), wide["wind_dir_cos"].mean()))
    st.caption(f"Forecast issued {latest['forecast_time'].max():%a %d %b %H:%M} ({TIMEZONE})")

    tiles = st.columns(6)
    tiles[0].metric("AQI peak", f"{wide['aqi'].max():.0f}")
    tiles[1].metric("Temperature", f"{wide['temperature'].min():.0f} to {wide['temperature'].max():.0f} °C")
    tiles[2].metric("Rain", f"{wide['precipitation'].sum():.1f} mm", f"{wide['rain'].max():.0%} max chance", delta_color="off", delta_arrow="off")
    tiles[3].metric("Humidity", f"{wide['humidity'].min():.0f} to {wide['humidity'].max():.0f} %")
    tiles[4].metric("UV peak", f"{wide['uv_index'].max():.1f}")
    tiles[5].metric("Wind", f"{wide['wind_speed'].mean():.0f} km/h {prevailing}", f"up to {wide['wind_speed'].max():.0f} km/h", delta_color="off", delta_arrow="off")

    columns = st.columns(2)
    for position, (metric, (title, unit)) in enumerate(METRICS.items()):
        with columns[position % 2]:
            if metric == "precipitation":
                chart(px.bar(wide, y=metric, title=title, range_y=[0, max(1, wide[metric].max() * 1.1)]), unit)
            elif metric == "rain":
                chart(px.line(wide, y=metric, title=title, range_y=[0, 1]), unit)
            elif metric == "wind_speed":
                chart(px.line(wide, y=metric, title="Wind speed and direction", hover_data=["direction"]), unit)
            else:
                chart(px.line(wide, y=metric, title=title), unit)
    with st.expander("Forecast table"):
        st.dataframe(wide[[*METRICS, "direction"]].round(2), width="stretch")

    st.subheader("Weather report")
    reports = load("weather_reports")
    if reports.empty:
        st.info("No report written yet.")
    else:
        report = reports.sort_values("run_time").iloc[-1]
        st.markdown(report["report"].replace("\n", "  \n"))
        st.caption(f"Written {report['run_time']:%a %d %b %H:%M} by {report['source']} ({report['trigger']} run)")


def activity_tab():
    alerts, ledger = load("alerts"), load("forecast_ledger")
    st.subheader("Active alerts")
    active = alerts[alerts["run_time"] == ledger["forecast_time"].max()] if not alerts.empty and not ledger.empty else alerts
    if active.empty:
        st.success("No hazards in the next 24 hours.")
    for (metric, severity, label), group in active.groupby(["metric", "severity", "label"]):
        with st.expander(f"{severity.upper()}: {label} ({metric}, peak {group['value'].iloc[0]})", expanded=True):
            for row in group.itertuples():
                st.markdown(f"**{row.audience.replace('_', ' ').capitalize()}:** {row.message}")
    if not alerts.empty:
        with st.expander("Alert history"):
            st.dataframe(alerts.sort_values("run_time", ascending=False), width="stretch", hide_index=True)

    st.subheader("LLM calls")
    calls = load("agent_call_log")
    if calls.empty:
        st.info("No LLM calls logged yet.")
        return
    tiles = st.columns(3)
    tiles[0].metric("Calls", len(calls))
    tiles[1].metric("Success rate", f"{(calls['status'] == 'success').mean():.0%}")
    tiles[2].metric("Median latency", f"{calls['latency_ms'].median():.0f} ms")
    st.dataframe(calls.sort_values("time", ascending=False), width="stretch", hide_index=True)

    st.subheader("Failed agent calls")
    failures = load("agent_failure_log")
    if failures.empty:
        st.success("No failed calls.")
    else:
        st.dataframe(failures.sort_values("time", ascending=False), width="stretch", hide_index=True)


def eda_tab():
    features = load("weather_features")
    if features.empty:
        st.info("No features yet. Run the feature pipeline first.")
        return
    features = features.set_index("timestamp").sort_index()
    metric = st.selectbox("Metric", list(METRICS), format_func=lambda name: METRICS[name][0])
    title, unit = METRICS[metric]
    series = features[metric]

    tiles = st.columns(5)
    tiles[0].metric("Mean", f"{series.mean():.2f}")
    tiles[1].metric("Std dev", f"{series.std():.2f}")
    tiles[2].metric("Min", f"{series.min():.2f}")
    tiles[3].metric("Max", f"{series.max():.2f}")
    tiles[4].metric(f"{HORIZON}h autocorrelation", f"{series.autocorr(HORIZON):.2f}")

    left, right = st.columns(2)
    with left:
        chart(px.line(series.resample("D").mean(), title=f"{title}: daily mean").update_layout(showlegend=False), unit)
        chart(px.bar(series.groupby(series.index.hour).mean(), title=f"{title}: mean by hour of day").update_layout(showlegend=False), unit)
    with right:
        chart(px.histogram(series, nbins=40, title=f"{title}: distribution").update_layout(showlegend=False), "hours")
        chart(px.bar(series.groupby(series.index.month).mean(), title=f"{title}: mean by month").update_layout(showlegend=False), unit)

    st.subheader("Correlation between observed variables")
    correlation = px.imshow(features[BASE].corr(), color_continuous_scale=DIVERGING, zmin=-1, zmax=1, aspect="auto")
    st.plotly_chart(correlation.update_layout(height=480, margin={"l": 0, "r": 0, "t": 10, "b": 0}), width="stretch")

    st.subheader("Missing raw observations by source")
    raw = load("raw_observations")
    missing = raw.drop(columns="timestamp").isna().mean().mul(100).round(1).rename("missing %")
    st.dataframe(missing.sort_values(ascending=False), width="stretch")


def explain_tab():
    metrics = load("model_metrics")
    if metrics.empty:
        st.info("No trained models yet. Run the training pipeline first.")
        return
    latest = metrics[metrics["trained_at"] == metrics["trained_at"].max()]
    st.subheader("Validation scores from the latest training run")
    st.caption("Naive is the value from 24 hours earlier. Selected marks the model promoted to the registry in this run.")
    st.dataframe(
        latest.sort_values(["target", "rmse"])[["target", "family", "rmse", "mae", "r2", "selected"]].round(3),
        width="stretch",
        hide_index=True,
    )

    st.subheader("SHAP feature importance (Random Forest)")
    importance = load("shap_importance")
    importance = importance[importance["trained_at"] == importance["trained_at"].max()]
    target = st.selectbox("Target", sorted(importance["target"].unique()))
    top = importance[importance["target"] == target].nlargest(15, "importance").sort_values("importance")
    chart(px.bar(top, x="importance", y="feature", orientation="h", title=f"Top features for {target}"))
    st.caption("Mean absolute SHAP value over a sample of validation hours.")


def drift_tab():
    log = load("drift_log")
    if log.empty:
        st.info("No drift checks logged yet.")
        return
    latest = log[log["time"] == log["time"].max()]
    events = log[log["drifted"]].sort_values("time", ascending=False)
    tiles = st.columns(3)
    tiles[0].metric("Drift events", len(events))
    tiles[1].metric("Retraining runs triggered", events.loc[events["action"] == "retrain_triggered", "time"].nunique())
    tiles[2].metric("Drifting now", int(latest["drifted"].sum()))

    st.subheader("Latest check")
    st.caption("Data drift: shift of the 7-day mean from the training mean, in training standard deviations. Model drift: 7-day forecast RMSE divided by validation RMSE.")
    columns = ["metric", "drift_type", "score", "threshold", "drifted", "action"]
    st.dataframe(latest.sort_values("score", ascending=False)[columns].round(2), width="stretch", hide_index=True)

    st.subheader("Drift events")
    if events.empty:
        st.success("No drift events so far.")
    else:
        st.dataframe(events[["time", *columns]].round(2), width="stretch", hide_index=True)

    st.subheader("Score history")
    left, right = st.columns(2)
    drift_type = left.selectbox("Drift type", sorted(log["drift_type"].unique()))
    metric = right.selectbox("Metric", sorted(log.loc[log["drift_type"] == drift_type, "metric"].unique()))
    history = log[(log["drift_type"] == drift_type) & (log["metric"] == metric)].sort_values("time")
    figure = px.line(history, x="time", y="score", title=f"{drift_type.capitalize()} drift score: {metric}")
    figure.add_hline(y=history["threshold"].iloc[-1], line_dash="dot", annotation_text="threshold")
    chart(figure, "score")


st.title(f"{CITY} 24-hour weather and air quality forecast")
tabs = st.tabs(["Forecast", "Agent activity", "EDA", "Explainability", "Drift"])
for tab, render in zip(tabs, [forecast_tab, activity_tab, eda_tab, explain_tab, drift_tab]):
    with tab:
        render()
