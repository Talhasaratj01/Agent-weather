import logging

import numpy as np
import pandas as pd
import shap
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src import store
from src.config import HORIZON, TARGETS, VALIDATION_FRACTION
from src.features import BASE, FEATURES
from src.models import CANDIDATES, Naive, RandomForest, predict

log = logging.getLogger(__name__)

SHAP_SAMPLES = 200


def evaluate(actual, predicted):
    return {
        "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
        "mae": float(mean_absolute_error(actual, predicted)),
        "r2": float(r2_score(actual, predicted)),
    }


def shap_importance(forest, sample):
    values = shap.TreeExplainer(forest.model).shap_values(sample)
    return np.abs(values).mean(axis=0)


def run():
    features = store.read("weather_features").set_index("timestamp").sort_index()
    labelled = features.dropna(subset=[f"target_{target}" for target in TARGETS])
    split = int(len(labelled) * (1 - VALIDATION_FRACTION))
    # The last HORIZON training rows have targets inside the validation window.
    train, validation = labelled.iloc[: split - HORIZON], labelled.iloc[split:]
    sample = validation[FEATURES].sample(min(SHAP_SAMPLES, len(validation)), random_state=0)

    incumbent = store.load_model()
    trained_at = pd.Timestamp.now("UTC").tz_localize(None).floor("s")
    bundle = {
        "trained_at": trained_at,
        "models": {},
        "val_rmse": {},
        "reference": {name: (train[name].mean(), train[name].std()) for name in BASE},
    }
    metrics, importance, promoted = [], [], False

    for target in TARGETS:
        actual = validation[f"target_{target}"]

        def score(model):
            return evaluate(actual, predict(model, labelled)[split:])

        baseline = score(Naive(target))
        scored = [(model, score(model)) for model in (family(target).fit(train) for family in CANDIDATES)]
        best, best_score = min(scored, key=lambda pair: pair[1]["rmse"])
        challenger = best
        if incumbent:
            current = incumbent["models"][target]
            current_score = score(current)
            if current_score["rmse"] <= best_score["rmse"]:
                best, best_score = current, current_score
        promoted |= best is challenger
        bundle["models"][target], bundle["val_rmse"][target] = best, best_score["rmse"]

        metrics.append({"trained_at": trained_at, "target": target, "family": Naive.family, **baseline, "selected": False})
        for model, result in scored:
            metrics.append(
                {"trained_at": trained_at, "target": target, "family": model.family, **result, "selected": model is best}
            )
            if isinstance(model, RandomForest):
                importance += [
                    {"trained_at": trained_at, "target": target, "feature": feature, "importance": float(value)}
                    for feature, value in zip(FEATURES, shap_importance(model, sample))
                ]
        log.info(
            "%s: %s rmse %.3f (naive %.3f), %s",
            target,
            best.family,
            best_score["rmse"],
            baseline["rmse"],
            "promoted" if best is challenger else "incumbent kept",
        )

    if promoted:
        store.save_model(bundle, {f"{target}_rmse": rmse for target, rmse in bundle["val_rmse"].items()})
    store.insert("model_metrics", pd.DataFrame(metrics))
    store.insert("shap_importance", pd.DataFrame(importance))


if __name__ == "__main__":
    run()
