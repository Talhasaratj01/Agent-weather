import pandas as pd

from src import store
from src.config import CITY, TIMEZONE
from src.features import compass, wind_direction
from src.llm import ask

PROMPT = """You are a weather reporter for {city}. Write one news-style weather report for the next 24 hours:
a headline followed by 150 to 200 words of plain prose. Use only the figures below and mention every active alert.

Forecast:
{summary}

Active alerts:
{alerts}"""


def local_date(timestamp):
    return timestamp.tz_localize("UTC").tz_convert(TIMEZONE).date()


def report_due(state):
    if state["new_alert"]:
        return True
    reports = store.read("weather_reports")
    return reports.empty or local_date(reports["run_time"].max()) < local_date(state["run_time"])


def summarize(forecast):
    wide = forecast.pivot(index="target_time", columns="metric", values="forecast")
    direction = compass(wind_direction(wide["wind_dir_sin"].mean(), wide["wind_dir_cos"].mean()))
    return "\n".join(
        [
            f"Temperature: {wide['temperature'].min():.0f} to {wide['temperature'].max():.0f} °C",
            f"Humidity: {wide['humidity'].min():.0f} to {wide['humidity'].max():.0f} %",
            f"Air quality index: average {wide['aqi'].mean():.0f}, peak {wide['aqi'].max():.0f}",
            f"Precipitation: {wide['precipitation'].sum():.1f} mm in total, rain probability up to {wide['rain'].max():.0%}",
            f"UV index: peak {wide['uv_index'].max():.1f}",
            f"Wind: average {wide['wind_speed'].mean():.0f} km/h, up to {wide['wind_speed'].max():.0f} km/h, from the {direction}",
        ]
    )


def report_agent(state):
    summary = summarize(state["forecast"])
    public = state["alerts"][state["alerts"]["audience"] == "general_public"]
    alerts = "\n".join(public["message"]) or "None"
    report, calls = ask("report_agent", PROMPT.format(city=CITY, summary=summary, alerts=alerts), str.strip)
    source = "llm"
    if report is None:
        source = "fallback"
        report = f"{CITY} weather for the next 24 hours\n\n{summary}\n\nAlerts:\n{alerts}"
    store.insert(
        "weather_reports",
        pd.DataFrame(
            [
                {
                    "run_time": state["run_time"],
                    "report": report,
                    "source": source,
                    "trigger": "new_alert" if state["new_alert"] else "daily",
                }
            ]
        ),
    )
    return {"llm_calls": calls}
