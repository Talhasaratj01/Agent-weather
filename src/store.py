import os
import tempfile
from functools import lru_cache
from pathlib import Path

import hopsworks
import joblib
import pandas as pd

MODEL_NAME = "weather_forecaster"
GROUPS = {
    "raw_observations": (["timestamp"], "timestamp"),
    "weather_features": (["timestamp"], "timestamp"),
    "forecast_ledger": (["target_time", "metric"], "target_time"),
    "alerts": (["run_time", "metric", "audience"], "run_time"),
    "weather_reports": (["run_time"], "run_time"),
    "agent_call_log": (["time", "agent", "model"], "time"),
    "agent_failure_log": (["time", "agent", "model"], "time"),
    "drift_log": (["time", "metric", "drift_type"], "time"),
    "model_metrics": (["trained_at", "target", "family"], "trained_at"),
    "shap_importance": (["trained_at", "target", "feature"], "trained_at"),
}


@lru_cache
def _project():
    return hopsworks.login(project=os.getenv("HOPSWORKS_PROJECT"))


def _group(name):
    primary_key, event_time = GROUPS[name]
    return _project().get_feature_store().get_or_create_feature_group(
        name=name, version=1, primary_key=primary_key, event_time=event_time
    )


def insert(name, frame):
    if not frame.empty:
        _group(name).insert(frame)


def read(name):
    group = _group(name)
    if group.id is None:
        return pd.DataFrame()
    frame = group.read()
    for column in frame.select_dtypes("datetimetz"):
        frame[column] = frame[column].dt.tz_convert(None)
    return frame


def save_model(bundle, metrics):
    with tempfile.TemporaryDirectory() as directory:
        joblib.dump(bundle, Path(directory) / "bundle.joblib", compress=3)
        _project().get_model_registry().python.create_model(name=MODEL_NAME, metrics=metrics).save(directory)


def load_model():
    versions = _project().get_model_registry().get_models(MODEL_NAME)
    if not versions:
        return None
    latest = max(versions, key=lambda model: model.version)
    return joblib.load(Path(latest.download()) / "bundle.joblib")
