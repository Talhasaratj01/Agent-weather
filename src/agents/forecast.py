import numpy as np
import pandas as pd

from src import store
from src.config import BOUNDS, HORIZON
from src.models import LEAD, SEQUENCE_LENGTH, predict


def predict_with_range(target, model, recent, interval):
    values = predict(model, recent)[-HORIZON:]
    low, high = interval.get(target, (np.nan, np.nan))
    return {
        "forecast": values,
        "lower": np.clip(values + low, *BOUNDS[target]),
        "upper": np.clip(values + high, *BOUNDS[target]),
    }


def forecast_agent(state):
    features = store.read("weather_features").set_index("timestamp").sort_index()
    ledger = store.read("forecast_ledger")
    bundle = store.load_model()
    if bundle is None:
        raise RuntimeError("No model in the registry; run the training pipeline first")

    recent = features.tail(HORIZON + SEQUENCE_LENGTH)
    forecast = pd.concat(
        pd.DataFrame(
            {
                "target_time": recent.index[-HORIZON:] + LEAD,
                "metric": target,
                **predict_with_range(target, model, recent, bundle.get("interval", {})),
                "model": model.family,
            }
        )
        for target, model in bundle["models"].items()
    ).assign(forecast_time=state["run_time"])
    store.insert("forecast_ledger", forecast)
    return {"features": features, "bundle": bundle, "ledger": ledger, "forecast": forecast}
