import logging
import os

import numpy as np
import pandas as pd
import requests

from src import store
from src.config import (
    DATA_DRIFT_THRESHOLD,
    DATA_DRIFT_WINDOW,
    HORIZON,
    MODEL_DRIFT_THRESHOLD,
    MODEL_DRIFT_WINDOW,
    RETRAIN_COOLDOWN_HOURS,
    TARGETS,
)

log = logging.getLogger(__name__)


def data_drift(features, reference):
    """Shift of the live mean from the training mean, in training standard deviations."""
    live = features.tail(DATA_DRIFT_WINDOW)
    return [
        {
            "metric": name,
            "drift_type": "data",
            "score": float(abs(live[name].mean() - mean) / std),
            "threshold": DATA_DRIFT_THRESHOLD,
        }
        for name, (mean, std) in reference.items()
    ]


def model_drift(features, ledger, val_rmse):
    """Recent forecast RMSE as a multiple of the validation RMSE."""
    if ledger.empty:
        return []
    actual = features[TARGETS].rename_axis("target_time").reset_index().melt("target_time", var_name="metric", value_name="actual")
    scored = ledger.merge(actual, on=["target_time", "metric"])
    scored = scored[scored["target_time"] > features.index.max() - pd.Timedelta(hours=MODEL_DRIFT_WINDOW)]
    return [
        {
            "metric": metric,
            "drift_type": "model",
            "score": float(np.sqrt(((rows["forecast"] - rows["actual"]) ** 2).mean()) / val_rmse[metric]),
            "threshold": MODEL_DRIFT_THRESHOLD,
        }
        for metric, rows in scored.groupby("metric")
        if len(rows) >= HORIZON
    ]


def request_training():
    try:
        response = requests.post(
            f"https://api.github.com/repos/{os.getenv('GITHUB_REPOSITORY')}/actions/workflows/training.yml/dispatches",
            headers={"Authorization": f"Bearer {os.getenv('GITHUB_TOKEN')}", "Accept": "application/vnd.github+json"},
            json={"ref": os.getenv("GITHUB_REF_NAME", "main")},
            timeout=30,
        )
    except requests.RequestException as error:
        log.warning("training dispatch failed: %s", error)
        return False
    return response.status_code == 204


def choose_action(run_time):
    history = store.read("drift_log")
    if not history.empty:
        triggered = history.loc[history["action"] == "retrain_triggered", "time"]
        if (run_time - triggered.max()) < pd.Timedelta(hours=RETRAIN_COOLDOWN_HOURS):
            return "team_alerted"
    return "retrain_triggered" if request_training() else "retrain_request_failed"


def drift_agent(state):
    checks = pd.DataFrame(
        data_drift(state["features"], state["bundle"]["reference"])
        + model_drift(state["features"], state["ledger"], state["bundle"]["val_rmse"])
    ).assign(time=state["run_time"])
    checks["drifted"] = checks["score"] > checks["threshold"]
    checks["action"] = "none"

    drifted = checks[checks["drifted"]]
    if not drifted.empty:
        action = choose_action(state["run_time"])
        checks.loc[checks["drifted"], "action"] = action
        summary = "; ".join(
            f"{row.drift_type} drift on {row.metric} (score {row.score:.2f}, threshold {row.threshold})"
            for row in drifted.itertuples()
        )
        log.warning("%s -> %s", summary, action)
        store.insert(
            "alerts",
            pd.DataFrame(
                [
                    {
                        "run_time": state["run_time"],
                        "metric": "drift",
                        "severity": "high",
                        "label": "drift detected",
                        "value": float(drifted["score"].max()),
                        "peak_time": state["run_time"],
                        "audience": "team",
                        "message": f"{summary}. Action: {action}.",
                        "source": "rule",
                    }
                ]
            ),
        )
    store.insert("drift_log", checks)
    return {}
