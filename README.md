# Karachi 24-hour weather and air quality forecast

Forecasts six metrics for Karachi 24 hours ahead: AQI, temperature, precipitation (mm and rain probability), humidity, UV index, and wind (speed and direction). Everything runs on free managed services: GitHub Actions for scheduling, Hopsworks for the Feature Store and Model Registry, Groq for the LLM, and Streamlit Community Cloud for the dashboard.

Dashboard: _add the deployed URL here_

Report: [REPORT.md](REPORT.md)

## How it works

```
hourly (GitHub Actions)                       daily, or on drift (GitHub Actions)
  feature_pipeline  -> Hopsworks features       training_pipeline -> Model Registry
  agents/graph      -> forecast, alerts,
                       report, drift check ---- drift over threshold triggers training
dashboard (Streamlit) reads everything from Hopsworks
```

| Path | Purpose |
|---|---|
| `src/sources.py` | Fetches Open-Meteo, OpenWeather and AQICN |
| `src/features.py` | Fusion, imputation, feature engineering, targets |
| `src/feature_pipeline.py` | Hourly ingestion and historical backfill (same code, `--days`) |
| `src/models.py` | Naive baseline, Random Forest, Prophet, LSTM |
| `src/training_pipeline.py` | Trains, evaluates, promotes models, computes SHAP |
| `src/agents/` | LangGraph graph with the Forecast, Alert, Weather Report and Drift agents |
| `src/llm.py` | Groq call with model fallback and per-call logging |
| `src/store.py` | Hopsworks Feature Store and Model Registry access |
| `app.py` | Streamlit dashboard |

## Data

| Source | Used for | Key |
|---|---|---|
| Open-Meteo | Hourly weather, UV index, US AQI and pollutants, past and present | none |
| OpenWeather | Current weather, pollutant history | free key |
| AQICN | Current station AQI | free token |

**Fusion.** Each source keeps its own columns in `raw_observations` (`om_`, `ow_`, `aqicn_`). One fused record per hour is built as the mean of the sources that reported a variable. Two variables use source priority instead: AQI (Open-Meteo, then AQICN) and wind direction (Open-Meteo, then OpenWeather). Open-Meteo leads for AQI because the backfill is built from it and a station reading is on a different footing from a model value; an angle cannot be averaged.

**Imputation.** After fusion, on a complete hourly index: linear interpolation for up to 6 hours into a gap, then the value from the same hour of the previous day, then forward fill. Wind direction is imputed as sine and cosine.

**Features.** Hour, day of week, month, cyclical hour; 1-hour change and 6-hour and 24-hour rolling means of the main variables. Targets are the observations shifted 24 hours ahead, so the newest 24 rows have no target and are used only for forecasting.

## Models

Each of nine targets (wind direction is two targets, sine and cosine; rain probability is the 0/1 rain indicator regressed and clipped to 0..1) gets three candidates from different families: Random Forest, Prophet with a 24-hour lag regressor, and an LSTM over the last 24 hours of features. The split is time-based (last 20% for validation, with a 24-hour gap). Every candidate is scored with RMSE, MAE and R² next to the naive baseline (the value 24 hours earlier). The registry model for a target is replaced only when the new best candidate beats the current one on the same validation window. SHAP values come from the Random Forest.

## Agents

One LangGraph graph: `forecast_agent -> alert_agent -> (report_agent) -> drift_agent`.

- **Forecast agent** loads the latest features and the registry model, forecasts each of the next 24 hours, and writes the Forecast Ledger.
- **Alert agent** applies the fixed thresholds in `src/config.py`, then asks the LLM to word each alert for the general public, sensitive groups and outdoor workers. If every model fails, templates are used.
- **Weather Report agent** runs when no report exists for the day or when a new alert appeared. LLM with a template fallback.
- **Drift agent** checks data drift (7-day mean of each observed variable against the training mean, in training standard deviations) and model drift (7-day forecast RMSE against validation RMSE). Over threshold it writes a team alert and dispatches the training workflow, at most once per 24 hours.

State between runs lives in Hopsworks feature groups: `forecast_ledger`, `alerts`, `weather_reports`, `drift_log`, `agent_call_log`, `agent_failure_log`.

## Setup

1. Create free accounts and keys for OpenWeather, AQICN, Hopsworks (create a project) and Groq.
2. Add the five values named in `.env.example` as GitHub Actions repository secrets.
3. Bootstrap from the Actions tab: run **Hourly features and agents** with `days` set to 1095 (the three-year backfill), then run **Model training**. After that both workflows run on their own schedule.
4. Deploy `app.py` on Streamlit Community Cloud and add the Hopsworks values to its secrets.

To run the pipelines locally instead, copy `.env.example` to `.env`, fill it in, and use Linux or Apple-silicon macOS (the Hopsworks Delta writer has no Windows build):

```
pip install -r requirements-pipeline.txt
python -m src.feature_pipeline --days 1095
python -m src.training_pipeline
python -m src.feature_pipeline
python -m src.agents.graph
```

To use another city, change `CITY`, `LATITUDE`, `LONGITUDE` and `TIMEZONE` in `src/config.py`.
