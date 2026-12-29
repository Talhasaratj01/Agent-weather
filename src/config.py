import logging
import operator
import os

from dotenv import load_dotenv

load_dotenv()
logging.basicConfig(level=logging.INFO)

CITY = "Karachi"
LATITUDE, LONGITUDE = 24.8607, 67.0011
TIMEZONE = "Asia/Karachi"

OPENWEATHER_API_KEY = os.getenv("OPENWEATHER_API_KEY")
AQICN_TOKEN = os.getenv("AQICN_TOKEN")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
LLM_MODELS = ["openai/gpt-oss-120b", "openai/gpt-oss-20b"]

REPOSITORY = os.getenv("GITHUB_REPOSITORY", "Talhasaratj01/Agent-weather")
SNAPSHOT_DAYS = 8

HORIZON = 24
RAIN_THRESHOLD_MM = 0.1
VALIDATION_FRACTION = 0.2
# Validation-error quantiles that bound the forecast range.
INTERVAL = (0.1, 0.9)

TARGETS = [
    "aqi",
    "temperature",
    "precipitation",
    "rain",
    "humidity",
    "uv_index",
    "wind_speed",
    "wind_dir_sin",
    "wind_dir_cos",
]
BOUNDS = {
    "aqi": (0, 500),
    "temperature": (-50, 60),
    "precipitation": (0, None),
    "rain": (0, 1),
    "humidity": (0, 100),
    "uv_index": (0, None),
    "wind_speed": (0, None),
    "wind_dir_sin": (-1, 1),
    "wind_dir_cos": (-1, 1),
}

# Ordered most severe first; the first rule a metric breaches wins.
ALERT_RULES = [
    ("aqi", operator.ge, 301, "severe", "hazardous air quality"),
    ("aqi", operator.ge, 201, "high", "very unhealthy air quality"),
    ("aqi", operator.ge, 151, "moderate", "unhealthy air quality"),
    ("aqi", operator.ge, 101, "low", "air unhealthy for sensitive groups"),
    ("temperature", operator.ge, 45, "severe", "extreme heat"),
    ("temperature", operator.ge, 40, "high", "heatwave"),
    ("temperature", operator.le, 5, "high", "cold wave"),
    ("precipitation", operator.ge, 16, "severe", "very heavy rain"),
    ("precipitation", operator.ge, 7.6, "high", "heavy rain"),
    ("rain", operator.ge, 0.7, "low", "rain likely"),
    ("humidity", operator.ge, 90, "moderate", "oppressive humidity"),
    ("uv_index", operator.ge, 11, "severe", "extreme UV"),
    ("uv_index", operator.ge, 8, "high", "very high UV"),
    ("uv_index", operator.ge, 6, "moderate", "high UV"),
    ("wind_speed", operator.ge, 62, "severe", "gale-force wind"),
    ("wind_speed", operator.ge, 39, "high", "strong wind"),
]

DATA_DRIFT_WINDOW = 168
DATA_DRIFT_THRESHOLD = 2.0
MODEL_DRIFT_WINDOW = 168
MODEL_DRIFT_THRESHOLD = 2.0
RETRAIN_COOLDOWN_HOURS = 24
