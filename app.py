import os

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

from src import store
from src.config import BOUNDS, CITY, HORIZON, REPOSITORY, TIMEZONE
from src.features import BASE, COMPASS, compass, wind_direction

BLUE = "#2a78d6"
BAND = "rgba(42, 120, 214, 0.18)"
DIVERGING = ["#2a78d6", "#f0efec", "#e34948"]
SPEED_COLORS = ["#c6dbef", "#6baed6", "#2171b5", "#08306b"]
WORKFLOW_URL = f"https://api.github.com/repos/{REPOSITORY}/actions/workflows/hourly.yml"
px.defaults.color_discrete_sequence = [BLUE]
METRICS = {
    "aqi": ("Air quality index", "US AQI"),
    "temperature": ("Temperature", "°C"),
    "precipitation": ("Precipitation", "mm"),
    "rain": ("Rain probability", "probability"),
    "humidity": ("Humidity", "%"),
    "uv_index": ("UV index", "index"),
    "wind_speed": ("Wind speed", "km/h"),
}
# From the three years of hourly data, 20 Dec 2023 to 29 Dec 2026, in Karachi time.
FINDINGS = {
    "aqi": "Mean 88. Above 101 (unhealthy for sensitive groups) in 23% of hours and above 150 in 2.5%. "
    "Air is worst in winter: above 101 in 62% of January hours and 55% of December hours, against 2% in August. "
    "AQI rises with air pressure (r = 0.43) and falls with wind speed (r = -0.36): calm winter air traps pollution. "
    "PM2.5 follows AQI most closely (r = 0.73).",
    "temperature": "Mean 26.6 °C, from 8.4 to 41.6 °C. Warmest in June (mean 30.7 °C), coolest in January (19.5 °C). "
    "The daily cycle runs from 23.5 °C at 06:00 to 30.6 °C at 14:00. "
    "The 24-hour autocorrelation is 0.97, so \"same as yesterday\" is already a strong forecast.",
    "precipitation": "Dry in 94% of hours: only 1,700 hours had 0.1 mm or more. "
    "The monsoon (June to September) brought 87% of all rain, August alone 43%. "
    "Rain comes in short, heavy spells of up to 16.5 mm in an hour, so the 24-hour autocorrelation is only 0.08.",
    "rain": "1 when at least 0.1 mm fell in the hour. 6.4% of hours are wet: 29% in August and almost none in November. "
    "Because nine hours in ten are dry, a forecast of \"no rain\" is right most of the time, which makes this the hardest target.",
    "humidity": "Mean 65%. Most humid in August (mean 80%), driest in December (44%). "
    "Highest at dawn (78% at 06:00) and lowest in the early afternoon (47% at 13:00).",
    "uv_index": "Zero at night, so 49% of hours are exactly 0. The daily peak is at 13:00 (mean 6.3) "
    "and the highest value in three years is 7.85, which is why a \"high UV\" alert at 6 was added. "
    "The 24-hour autocorrelation is 0.98: the daily cycle dominates.",
    "wind_speed": "Mean 12.6 km/h. Windiest in June (mean 16.8 km/h) with the monsoon sea breeze, calmest in November (8.1 km/h). "
    "Strongest in the afternoon (16 km/h at 16:00). The highest value is 46.6 km/h, on 31 Aug 2024.",
}
OUTLIER_NOTE = (
    "No value is outside its physical limits. The values flagged by the 1.5 × IQR rule are real events, "
    "not sensor errors: winter smog (AQI up to 181), monsoon storms (wind 46.6 km/h on 31 Aug 2024) "
    "and the May 2024 heatwave (41.6 °C). They are kept, because these are the events the alerts are for. "
    "Precipitation and the rain flag are zero in 94% of hours, so the IQR rule flags every wet hour and says little for them."
)
WIND_NOTE = (
    "The sea breeze dominates: wind is from the west or south-west in 63% of hours, and in 89% of monsoon hours. "
    "In winter it turns to a land breeze from the north-east (36% of winter hours) and north. "
    "Land-breeze hours (N, NE, E) have the worst air, mean AQI 99 to 105, "
    "while sea-breeze hours (W, SW) have the cleanest air (81 to 83) and the strongest wind (14.5 km/h)."
)

st.set_page_config(page_title=f"{CITY} Weather Agent", layout="wide")


@st.cache_data(ttl=900, show_spinner="Loading from Hopsworks")
def load(name):
    frame = store.read(name)
    for column in frame.select_dtypes("datetime"):
        frame[column] = frame[column].dt.tz_localize("UTC").dt.tz_convert(TIMEZONE)
    return frame


def chart(figure, unit=None):
    figure.update_layout(height=280, margin={"l": 0, "r": 0, "t": 40, "b": 0}, xaxis_title=None, yaxis_title=unit)
    st.plotly_chart(figure, width="stretch")


def forecast_chart(latest, wide, metric, title, unit):
    rows = latest[latest["metric"] == metric].set_index("target_time").sort_index()
    if metric == "precipitation":
        figure = px.bar(
            rows,
            y="forecast",
            title=title,
            error_y=rows["upper"] - rows["forecast"],
            error_y_minus=rows["forecast"] - rows["lower"],
            range_y=[0, max(1, rows["upper"].max() * 1.1)],
        )
        chart(figure, unit)
        return
    detail = wide["direction"] if metric == "wind_speed" else pd.Series("", index=wide.index)
    figure = go.Figure(
        [
            go.Scatter(x=rows.index, y=rows["upper"], mode="lines", line={"width": 0}, hoverinfo="skip"),
            go.Scatter(x=rows.index, y=rows["lower"], mode="lines", line={"width": 0}, fill="tonexty", fillcolor=BAND, hoverinfo="skip"),
            go.Scatter(
                x=rows.index,
                y=rows["forecast"],
                mode="lines",
                line={"color": BLUE, "width": 2},
                customdata=rows[["lower", "upper"]].assign(detail=detail).to_numpy(dtype=object),
                hovertemplate="%{y:.2f} (range %{customdata[0]:.2f} to %{customdata[1]:.2f}) %{customdata[2]}<extra></extra>",
            ),
        ]
    ).update_layout(title=title, showlegend=False)
    if metric == "rain":
        figure.update_yaxes(range=[0, 1])
    chart(figure, unit)


def forecast_tab():
    ledger = load("forecast_ledger")
    if ledger.empty:
        st.info("No forecast yet. Run the agent graph first.")
        return
    if not ledger.attrs.get("hopsworks", True):
        st.warning("Hopsworks is unavailable, so this page shows the copy saved on the fallback branch.")
    latest = ledger[ledger["forecast_time"] == ledger["forecast_time"].max()]
    wide = latest.pivot(index="target_time", columns="metric", values="forecast")
    wide["direction"] = [compass(angle) for angle in wind_direction(wide["wind_dir_sin"], wide["wind_dir_cos"])]
    prevailing = compass(wind_direction(wide["wind_dir_sin"].mean(), wide["wind_dir_cos"].mean()))
    st.caption(
        f"Forecast issued {latest['forecast_time'].max():%a %d %b %H:%M} ({TIMEZONE}). "
        "The shaded band is the range that held 80% of validation errors."
    )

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
            forecast_chart(latest, wide, metric, "Wind speed and direction" if metric == "wind_speed" else title, unit)
    with st.expander("Forecast table"):
        table = latest[latest["metric"].isin(METRICS)].pivot(index="target_time", columns="metric", values=["forecast", "lower", "upper"])
        table.columns = [f"{metric} {value}" for value, metric in table.columns]
        st.dataframe(table[sorted(table.columns)].join(wide["direction"]).round(2), width="stretch")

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
    st.markdown(f"**Findings.** {FINDINGS[metric]}")

    st.subheader("Outlier check")
    low, high = series.quantile([0.25, 0.75])
    fence = 1.5 * (high - low)
    flagged = series[(series < low - fence) | (series > high + fence)]
    lower, upper = BOUNDS[metric]
    impossible = series[(series < lower) | (series > upper if upper is not None else False)]
    tiles = st.columns(3)
    tiles[0].metric("Outside 1.5 × IQR", f"{len(flagged):,}", f"{len(flagged) / len(series):.1%} of hours", delta_color="off", delta_arrow="off")
    tiles[1].metric("IQR fences", f"{low - fence:.1f} to {high + fence:.1f}")
    tiles[2].metric("Outside physical limits", f"{len(impossible):,}")
    left, right = st.columns(2)
    with left:
        chart(px.box(series.to_frame(), x=series.index.month, y=metric, title=f"{title} by month").update_layout(xaxis_title="month"), unit)
    with right:
        st.caption("Most extreme hours")
        st.dataframe(series.nlargest(8).rename(f"{title} ({unit})").round(2), width="stretch")
    st.caption(OUTLIER_NOTE)

    st.subheader("Wind direction")
    sector = pd.Series([compass(angle) for angle in wind_direction(features["wind_dir_sin"], features["wind_dir_cos"])], index=features.index)
    speed = pd.cut(features["wind_speed"], [-0.1, 5, 10, 20, np.inf], labels=["0-5 km/h", "5-10 km/h", "10-20 km/h", "over 20 km/h"])
    rose = pd.crosstab(sector, speed, normalize=True).mul(100).reindex(COMPASS).stack().rename("share").reset_index()
    rose.columns = ["direction", "speed", "share"]
    figure = px.bar_polar(rose, r="share", theta="direction", color="speed", color_discrete_sequence=SPEED_COLORS, title="Share of hours by direction the wind blows from (%)")
    left, right = st.columns(2)
    with left:
        st.plotly_chart(figure.update_layout(height=380, margin={"l": 30, "r": 30, "t": 50, "b": 30}), width="stretch")
    with right:
        by_sector = features.groupby(sector)[["aqi", "wind_speed"]].mean().reindex(COMPASS).round(1)
        st.caption("Mean AQI and wind speed by direction")
        st.dataframe(by_sector, width="stretch")
    st.caption(WIND_NOTE)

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
    ledger = load("forecast_ledger")
    if not ledger.empty:
        st.subheader("Live models")
        live = ledger.loc[ledger["forecast_time"] == ledger["forecast_time"].max(), ["metric", "model"]].drop_duplicates("metric")
        live = live.rename(columns={"metric": "target", "model": "family"}).merge(latest, on=["target", "family"], how="left")
        st.caption("The model behind the latest forecast for each target, with its validation scores from the latest training run.")
        st.dataframe(live[["target", "family", "rmse", "mae", "r2"]].round(3), width="stretch", hide_index=True)

    st.subheader("Validation scores from the latest training run")
    st.caption(
        "Naive is the value from 24 hours earlier. Selected marks the family with the lowest RMSE, "
        "which is then refit on all the data and deployed."
    )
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


def github(method, path="", **kwargs):
    headers = {"Authorization": f"Bearer {os.getenv('GITHUB_TOKEN')}", "Accept": "application/vnd.github+json"}
    response = requests.request(method, WORKFLOW_URL + path, headers=headers, timeout=30, **kwargs)
    response.raise_for_status()
    return response


@st.fragment(run_every=20)
def live_status():
    started = st.session_state["live_since"] - pd.Timedelta(minutes=1)
    runs = [
        run
        for run in github("GET", "/runs", params={"event": "workflow_dispatch", "per_page": 5}).json()["workflow_runs"]
        if pd.Timestamp(run["created_at"]) >= started
    ]
    if not runs:
        st.info("Starting the run...")
    elif runs[0]["status"] != "completed":
        st.info(f"Running the models and agents. This takes about five minutes; the page updates when it is done. [Follow it on GitHub]({runs[0]['html_url']})")
    else:
        del st.session_state["live_since"]
        if runs[0]["conclusion"] == "success":
            st.session_state["live_done"] = True
            st.cache_data.clear()
            st.rerun()
        st.error(f"The live run failed. [See the log]({runs[0]['html_url']})")


def live_inference():
    left, right = st.columns([1, 3])
    clicked = left.button(
        "Run live forecast now",
        disabled=not os.getenv("GITHUB_TOKEN") or "live_since" in st.session_state,
        help="Fetches the latest data and runs the models and the alert and report agents on GitHub Actions.",
    )
    with right:
        if st.session_state.pop("live_done", False):
            st.success("Live run finished. The page shows its forecast, alerts and report.")
        if clicked:
            try:
                runs = github("GET", "/runs", params={"per_page": 5}).json()["workflow_runs"]
                if any(run["status"] != "completed" for run in runs):
                    st.info("A run is already in progress. Its results will appear here when it finishes.")
                else:
                    github("POST", "/dispatches", json={"ref": "main", "inputs": {"live": "true"}})
                    st.session_state["live_since"] = pd.Timestamp.now("UTC")
            except requests.RequestException as error:
                st.error(f"Could not start the run: {error}")
        if "live_since" in st.session_state:
            live_status()


st.title(f"{CITY} 24-hour weather and air quality forecast")
live_inference()
tabs = st.tabs(["Forecast", "Agent activity", "EDA", "Explainability", "Drift"])
for tab, render in zip(tabs, [forecast_tab, activity_tab, eda_tab, explain_tab, drift_tab]):
    with tab:
        render()
