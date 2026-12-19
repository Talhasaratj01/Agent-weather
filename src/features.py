import logging

import numpy as np
import pandas as pd

from src.config import HORIZON, RAIN_THRESHOLD_MM, TARGETS, TIMEZONE

log = logging.getLogger(__name__)

BASE = [
    "temperature",
    "humidity",
    "precipitation",
    "wind_speed",
    "pressure",
    "cloud_cover",
    "uv_index",
    "aqi",
    "pm2_5",
    "pm10",
    "no2",
    "o3",
]
# Open-Meteo leads because the backfill is built from it; averaging would also be wrong for an angle.
PRIORITY = {
    "aqi": ["om_aqi", "aqicn_aqi"],
    "wind_direction": ["om_wind_direction", "ow_wind_direction"],
}
TRENDED = ["aqi", "temperature", "precipitation", "humidity", "uv_index", "wind_speed", "pressure", "pm2_5"]
TREND_STATS = ["change_1h", "mean_6h", "mean_24h"]
FEATURES = (
    BASE
    + ["wind_dir_sin", "wind_dir_cos", "rain", "hour", "day_of_week", "month", "hour_sin", "hour_cos"]
    + [f"{name}_{stat}" for name in TRENDED for stat in TREND_STATS]
)
COMPASS = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]


def fuse(raw):
    raw = raw.asfreq("h")
    fused = pd.DataFrame(index=raw.index)
    for name in BASE + ["wind_direction"]:
        if name in PRIORITY:
            fused[name] = raw[PRIORITY[name]].bfill(axis=1).iloc[:, 0]
        else:
            fused[name] = raw.filter(regex=f"^[a-z]+_{name}$").mean(axis=1)
    return fused


def impute(fused):
    angle = np.deg2rad(fused["wind_direction"])
    frame = fused.drop(columns="wind_direction").assign(wind_dir_sin=np.sin(angle), wind_dir_cos=np.cos(angle))
    filled = frame.interpolate(limit=6, limit_area="inside")
    filled = filled.fillna(filled.shift(24)).ffill().bfill()
    log.info("imputed %d of %d values", frame.isna().sum().sum(), frame.size)
    return filled


def engineer(frame):
    frame = frame.copy()
    local = frame.index.tz_localize("UTC").tz_convert(TIMEZONE)
    frame["rain"] = (frame["precipitation"] >= RAIN_THRESHOLD_MM).astype(float)
    frame["hour"] = local.hour
    frame["day_of_week"] = local.dayofweek
    frame["month"] = local.month
    frame["hour_sin"] = np.sin(2 * np.pi * local.hour / 24)
    frame["hour_cos"] = np.cos(2 * np.pi * local.hour / 24)
    for name in TRENDED:
        frame[f"{name}_change_1h"] = frame[name].diff().fillna(0.0)
        frame[f"{name}_mean_6h"] = frame[name].rolling(6, min_periods=1).mean()
        frame[f"{name}_mean_24h"] = frame[name].rolling(24, min_periods=1).mean()
    for target in TARGETS:
        frame[f"target_{target}"] = frame[target].shift(-HORIZON)
    return frame


def build_features(raw):
    return engineer(impute(fuse(raw)))


def wind_direction(sin, cos):
    return np.degrees(np.arctan2(sin, cos)) % 360


def compass(degrees):
    return COMPASS[int(round(degrees / 45)) % 8]
