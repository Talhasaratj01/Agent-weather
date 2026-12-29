import io
import logging
import os
import shutil
import tempfile
import time
from functools import lru_cache
from pathlib import Path

import hopsworks
import joblib
import pandas as pd
import requests

from src.config import REPOSITORY, SNAPSHOT_DAYS

log = logging.getLogger(__name__)

MODEL_NAME = "weather_forecaster"
GROUPS = {
    "raw_observations": (["timestamp"], "timestamp", 1),
    "weather_features": (["timestamp"], "timestamp", 1),
    "forecast_ledger": (["target_time", "metric", "forecast_time"], "target_time", 2),
    "alerts": (["run_time", "metric", "audience"], "run_time", 1),
    "weather_reports": (["run_time"], "run_time", 1),
    "agent_call_log": (["time", "agent", "model"], "time", 1),
    "agent_failure_log": (["time", "agent", "model"], "time", 1),
    "drift_log": (["time", "metric", "drift_type"], "time", 1),
    "model_metrics": (["trained_at", "target", "family"], "trained_at", 1),
    "shap_importance": (["trained_at", "target", "feature"], "trained_at", 1),
}
# The recent rows of these groups and the live model are also kept on the "fallback" branch,
# so the pipelines and the dashboard keep working while Hopsworks is unavailable.
SNAPSHOTS = ["raw_observations", "weather_features", "forecast_ledger", "alerts", "weather_reports", "agent_call_log", "drift_log"]
FALLBACK_DIR = Path("fallback")
FALLBACK_URL = f"https://raw.githubusercontent.com/{REPOSITORY}/fallback"
WRITE_HOPSWORKS = os.getenv("WRITE_HOPSWORKS", "true") == "true"


@lru_cache
def _project():
    return hopsworks.login(project=os.getenv("HOPSWORKS_PROJECT"))


def _group(name):
    primary_key, event_time, version = GROUPS[name]
    return _project().get_feature_store().get_or_create_feature_group(
        name=name, version=version, primary_key=primary_key, event_time=event_time
    )


def _read_hopsworks(name):
    group = _project().get_feature_store().get_feature_group(name, version=GROUPS[name][2])
    if group is None:
        return pd.DataFrame()
    frame = group.read()
    for column in frame.select_dtypes("datetimetz"):
        frame[column] = frame[column].dt.tz_convert(None)
    return frame


def _read_snapshot(name):
    path = FALLBACK_DIR / f"{name}.parquet"
    try:
        if FALLBACK_DIR.is_dir():
            return pd.read_parquet(path) if path.exists() else pd.DataFrame()
        response = requests.get(f"{FALLBACK_URL}/{name}.parquet", params={"t": int(time.time())}, timeout=30)
        response.raise_for_status()
        return pd.read_parquet(io.BytesIO(response.content))
    except Exception as error:
        log.warning("no snapshot of %s: %s", name, error)
        return pd.DataFrame()


def _merge(name, *frames):
    frames = [frame for frame in frames if not frame.empty]
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True).drop_duplicates(GROUPS[name][0], keep="last").reset_index(drop=True)


def insert(name, frame):
    if frame.empty:
        return
    if name in SNAPSHOTS and FALLBACK_DIR.is_dir():
        event_time = GROUPS[name][1]
        merged = _merge(name, _read_snapshot(name), frame)
        recent = merged[merged[event_time] > merged[event_time].max() - pd.Timedelta(days=SNAPSHOT_DAYS)]
        recent.to_parquet(FALLBACK_DIR / f"{name}.parquet", index=False)
    if WRITE_HOPSWORKS:
        try:
            _group(name).insert(frame)
        except Exception:
            log.exception("Hopsworks insert into %s failed", name)


def read(name, snapshot=True):
    """Hopsworks rows merged with the snapshot; the snapshot alone if Hopsworks fails."""
    try:
        frame, available = _read_hopsworks(name), True
    except Exception:
        if not snapshot:
            raise
        log.exception("Hopsworks read of %s failed; using the snapshot", name)
        frame, available = pd.DataFrame(), False
    if snapshot and name in SNAPSHOTS:
        frame = _merge(name, frame, _read_snapshot(name))
    frame.attrs["hopsworks"] = available
    return frame


def save_model(bundle, metrics):
    with tempfile.TemporaryDirectory() as directory:
        joblib.dump(bundle, Path(directory) / "bundle.joblib", compress=3)
        _project().get_model_registry().python.create_model(name=MODEL_NAME, metrics=metrics).save(directory)


def load_model():
    path = FALLBACK_DIR / "bundle.joblib"
    try:
        versions = _project().get_model_registry().get_models(MODEL_NAME)
        if versions:
            downloaded = Path(max(versions, key=lambda model: model.version).download()) / "bundle.joblib"
            if FALLBACK_DIR.is_dir():
                shutil.copyfile(downloaded, path)
            path = downloaded
    except Exception:
        log.exception("Model registry unavailable; using the saved copy")
    return joblib.load(path) if path.exists() else None
