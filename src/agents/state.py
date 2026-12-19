import operator
from typing import Annotated, TypedDict

import pandas as pd


class State(TypedDict, total=False):
    run_time: pd.Timestamp
    features: pd.DataFrame
    bundle: dict
    ledger: pd.DataFrame
    forecast: pd.DataFrame
    alerts: pd.DataFrame
    new_alert: bool
    llm_calls: Annotated[list, operator.add]
