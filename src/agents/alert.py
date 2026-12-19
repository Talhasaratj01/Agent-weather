import json
import operator

import pandas as pd

from src import store
from src.config import ALERT_RULES, CITY, TIMEZONE
from src.llm import ask

AUDIENCES = ["general_public", "sensitive_groups", "outdoor_workers"]
COLUMNS = ["run_time", "metric", "severity", "label", "value", "peak_time", "audience", "message", "source"]
PROMPT = """You write weather hazard alerts for {city}.
For each hazard below, write one short practical alert (at most two sentences) for each audience:
general_public, sensitive_groups (children, older adults, people with heart or lung conditions) and outdoor_workers.
Use only the facts given. Return only JSON shaped as
{{"<metric>": {{"general_public": "...", "sensitive_groups": "...", "outdoor_workers": "..."}}}}
with one key per hazard metric.

Hazards:
{hazards}"""
FALLBACK = {
    "general_public": "{label} is forecast around {when} ({metric} {value}). Limit time outdoors and follow local advice.",
    "sensitive_groups": "{label} is forecast around {when}. Children, older adults and people with heart or lung conditions should stay indoors where possible.",
    "outdoor_workers": "{label} is forecast around {when}. Reschedule strenuous outdoor work, take frequent breaks and use protective gear.",
}


def find_hazards(forecast):
    hazards = {}
    for metric, breached, threshold, severity, label in ALERT_RULES:
        if metric in hazards:
            continue
        series = forecast[forecast["metric"] == metric].set_index("target_time")["forecast"]
        peak_time = series.idxmax() if breached is operator.ge else series.idxmin()
        if breached(series[peak_time], threshold):
            hazards[metric] = {
                "metric": metric,
                "severity": severity,
                "label": label,
                "value": round(float(series[peak_time]), 1),
                "peak_time": peak_time,
            }
    return list(hazards.values())


def describe(hazard):
    when = hazard["peak_time"].tz_localize("UTC").tz_convert(TIMEZONE).strftime("%a %H:%M")
    return {**hazard, "label": hazard["label"].capitalize(), "when": when}


def write_messages(hazards):
    described = [describe(hazard) for hazard in hazards]

    def parse(text):
        messages = json.loads(text)
        return {h["metric"]: {audience: str(messages[h["metric"]][audience]) for audience in AUDIENCES} for h in hazards}

    prompt = PROMPT.format(
        city=CITY,
        hazards=json.dumps([{key: h[key] for key in ("metric", "label", "severity", "value", "when")} for h in described]),
    )
    messages, calls = ask("alert_agent", prompt, parse, response_format={"type": "json_object"})
    if messages:
        return messages, "llm", calls
    fallback = {h["metric"]: {audience: FALLBACK[audience].format(**h) for audience in AUDIENCES} for h in described}
    return fallback, "fallback", calls


def alert_agent(state):
    hazards = find_hazards(state["forecast"])
    if not hazards:
        return {"alerts": pd.DataFrame(columns=COLUMNS), "new_alert": False}

    stored, ledger = store.read("alerts"), state["ledger"]
    previous = set()
    if not stored.empty and not ledger.empty:
        last_run = stored[stored["run_time"] == ledger["forecast_time"].max()]
        previous = set(zip(last_run["metric"], last_run["severity"]))

    messages, source, calls = write_messages(hazards)
    alerts = pd.DataFrame(
        [
            {
                "run_time": state["run_time"],
                **hazard,
                "audience": audience,
                "message": messages[hazard["metric"]][audience],
                "source": source,
            }
            for hazard in hazards
            for audience in AUDIENCES
        ],
        columns=COLUMNS,
    )
    store.insert("alerts", alerts)
    return {
        "alerts": alerts,
        "new_alert": any((hazard["metric"], hazard["severity"]) not in previous for hazard in hazards),
        "llm_calls": calls,
    }
