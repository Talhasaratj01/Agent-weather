import pandas as pd

from src import store
from src.config import HORIZON
from src.models import LEAD, SEQUENCE_LENGTH, predict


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
                "forecast": predict(model, recent)[-HORIZON:],
                "model": model.family,
            }
        )
        for target, model in bundle["models"].items()
    ).assign(forecast_time=state["run_time"])
    store.insert("forecast_ledger", forecast)
    return {"features": features, "bundle": bundle, "ledger": ledger, "forecast": forecast}
