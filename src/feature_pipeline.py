import argparse

import pandas as pd

from src import store
from src.features import build_features
from src.sources import fetch_raw

CONTEXT = pd.Timedelta(days=2)


def run(days):
    end = pd.Timestamp.now("UTC").tz_localize(None).floor("h")
    start = end - pd.Timedelta(days=days)
    raw = fetch_raw(start, end)
    stored = store.read("raw_observations")
    if not stored.empty:
        raw = raw.combine_first(stored.set_index("timestamp")).loc[start - CONTEXT : end].rename_axis("timestamp")
    features = build_features(raw)
    store.insert("raw_observations", raw.loc[start:].reset_index())
    store.insert("weather_features", features.loc[start:].reset_index())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=int, default=2, help="days of history to rebuild; use 1095 to backfill three years")
    run(parser.parse_args().days)
