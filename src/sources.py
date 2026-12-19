import logging

import pandas as pd
import requests

from src.config import AQICN_TOKEN, LATITUDE, LONGITUDE, OPENWEATHER_API_KEY

log = logging.getLogger(__name__)

OPEN_METEO_WEATHER = {
    "temperature_2m": "temperature",
    "relative_humidity_2m": "humidity",
    "precipitation": "precipitation",
    "wind_speed_10m": "wind_speed",
    "wind_direction_10m": "wind_direction",
    "surface_pressure": "pressure",
    "cloud_cover": "cloud_cover",
    "uv_index": "uv_index",
}
OPEN_METEO_AIR = {
    "us_aqi": "aqi",
    "pm2_5": "pm2_5",
    "pm10": "pm10",
    "nitrogen_dioxide": "no2",
    "ozone": "o3",
}
OPENWEATHER_POLLUTANTS = ["pm2_5", "pm10", "no2", "o3"]
OPENWEATHER_WEATHER = ["temperature", "humidity", "precipitation", "wind_speed", "wind_direction", "pressure", "cloud_cover"]
RAW_COLUMNS = (
    [f"om_{name}" for name in (*OPEN_METEO_WEATHER.values(), *OPEN_METEO_AIR.values())]
    + [f"ow_{name}" for name in (*OPENWEATHER_WEATHER, *OPENWEATHER_POLLUTANTS)]
    + ["aqicn_aqi"]
)

OPENWEATHER_URL = "https://api.openweathermap.org/data/2.5"


def _get(url, params):
    response = requests.get(url, params=params, timeout=60)
    response.raise_for_status()
    return response.json()


def _open_meteo(url, variables, start, end):
    hourly = _get(
        url,
        {
            "latitude": LATITUDE,
            "longitude": LONGITUDE,
            "start_date": start.date().isoformat(),
            "end_date": end.date().isoformat(),
            "hourly": ",".join(variables),
            "timezone": "UTC",
        },
    )["hourly"]
    frame = pd.DataFrame(hourly)
    frame["timestamp"] = pd.to_datetime(frame.pop("time"))
    return frame.set_index("timestamp").rename(columns=lambda name: f"om_{variables[name]}")


def open_meteo(start, end):
    weather = _open_meteo("https://historical-forecast-api.open-meteo.com/v1/forecast", OPEN_METEO_WEATHER, start, end)
    air = _open_meteo("https://air-quality-api.open-meteo.com/v1/air-quality", OPEN_METEO_AIR, start, end)
    return weather.join(air)


def openweather(start, end):
    location = {"lat": LATITUDE, "lon": LONGITUDE, "appid": OPENWEATHER_API_KEY}
    history = _get(
        f"{OPENWEATHER_URL}/air_pollution/history",
        {**location, "start": int(start.timestamp()), "end": int(end.timestamp())},
    )["list"]
    air = pd.DataFrame(
        [
            {
                "timestamp": pd.to_datetime(item["dt"], unit="s").floor("h"),
                **{f"ow_{name}": item["components"][name] for name in OPENWEATHER_POLLUTANTS},
            }
            for item in history
        ],
        columns=["timestamp", *(f"ow_{name}" for name in OPENWEATHER_POLLUTANTS)],
    )
    current = _get(f"{OPENWEATHER_URL}/weather", {**location, "units": "metric"})
    weather = pd.DataFrame(
        {
            "ow_temperature": current["main"]["temp"],
            "ow_humidity": current["main"]["humidity"],
            "ow_precipitation": current.get("rain", {}).get("1h", 0.0),
            "ow_wind_speed": current["wind"]["speed"] * 3.6,
            "ow_wind_direction": current["wind"].get("deg"),
            "ow_pressure": current["main"].get("grnd_level", current["main"]["pressure"]),
            "ow_cloud_cover": current["clouds"]["all"],
        },
        index=pd.Index([end], name="timestamp"),
    )
    return air.groupby("timestamp").mean().join(weather, how="outer")


def aqicn(start, end):
    payload = _get(f"https://api.waqi.info/feed/geo:{LATITUDE};{LONGITUDE}/", {"token": AQICN_TOKEN})
    if payload["status"] != "ok":
        raise RuntimeError(payload["data"])
    measured = pd.Timestamp(payload["data"]["time"]["iso"]).tz_convert("UTC").tz_localize(None).floor("h")
    return pd.DataFrame({"aqicn_aqi": float(payload["data"]["aqi"])}, index=pd.Index([measured], name="timestamp"))


def fetch_raw(start, end):
    frames = []
    for source in (open_meteo, openweather, aqicn):
        try:
            frames.append(source(start, end))
        except Exception as error:
            log.warning("%s unavailable: %s", source.__name__, error)
    hours = pd.date_range(start, end, freq="h", name="timestamp")
    return pd.concat(frames, axis=1).reindex(index=hours, columns=RAW_COLUMNS).astype(float)
