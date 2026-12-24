# Report: Karachi 24-hour weather and air quality forecast

Status of the numbers in this report: sections 1 to 4 come from the first run of the deployed pipelines on GitHub Actions and Hopsworks on 19 Dec 2026, on three years of real Open-Meteo data (20 Dec 2023 to 19 Dec 2026, 26,281 hourly records). The drift calibration in 5.2 is a local replay on the same data. The live figures in section 5 cover the first five days of operation (19 Dec 19:35 to 24 Dec 13:57, Karachi time): 20 agent runs and ten training runs. That is still a short window; the dashboard shows the current logs.

## 1. Data sources

| Source | What it provides | Role |
|---|---|---|
| Open-Meteo (no key) | Hourly temperature, humidity, precipitation, wind speed and direction, pressure, cloud cover, UV index; US AQI, PM2.5, PM10, NO2, O3 | The only source with a free hourly history, so the three-year backfill is built from it. Also used every hour. |
| OpenWeather (free key) | Current weather, hourly pollutants for the last two days | Fallback for weather and pollutants in the hourly run. |
| AQICN (free token) | Current station AQI | Fallback for AQI in the hourly run. |

OpenWeather's UV index and weather history are only in One Call 3.0, which needs a payment card, so UV and the weather backfill come from Open-Meteo.

Every source keeps its own columns in the `raw_observations` feature group. The fused record for an hour takes each variable from the first source that reported it: Open-Meteo, then OpenWeather, then AQICN. Averaging was the first design and was dropped once real keys were in place, because the sources disagree far too much. Over 19 December, PM10 averaged 67 µg/m³ in Open-Meteo and 199 in OpenWeather, NO2 38 against 1.4, and the AQICN station reported AQI 100 while Open-Meteo's was 157. Only Open-Meteo has history, so an average would make every live record differ from the three years the models were trained on. A source that fails is logged and skipped, and the run continues on the others.

## 2. Imputation

Applied after fusion, on a complete hourly index, so a missing hour is an explicit empty row:

1. Linear interpolation, up to 6 hours into a gap.
2. The value from the same hour of the previous day, for longer gaps.
3. Forward fill, then backward fill at the very start of the series.

Wind direction is converted to sine and cosine before imputation. In the three-year backfill Open-Meteo had no gaps, so 0 of 367,934 values were imputed. The dashboard shows the share of missing values per raw source column.

## 3. Model choices

Nine targets cover the six metrics: AQI, temperature, precipitation (mm), rain (0/1, so the regression output clipped to 0..1 is the rain probability), humidity, UV index, wind speed, and wind direction as sine and cosine. Each target is the observation 24 hours ahead.

Three families are trained per target and the lowest validation RMSE wins:

- **Random Forest** (classical ML) on all 44 features.
- **Prophet** (statistical) with the current value as an extra regressor.
- **LSTM** (deep learning, PyTorch) over the last 24 hours of features.

The split is by time: the first 20,981 hours for training, a 24-hour gap, and the last 5,252 hours (13 May to 18 Dec 2026) for validation. The validation window covers the monsoon, so it contains 506 rainy hours. The naive baseline is the value 24 hours earlier.

Validation RMSE (lower is better; the promoted model is in bold):

| Target | Naive | Random Forest | Prophet | LSTM |
|---|---|---|---|---|
| AQI | 13.414 | **10.647** | 12.632 | 12.876 |
| Temperature (°C) | 0.897 | **0.865** | 1.313 | 1.005 |
| Precipitation (mm) | 0.066 | **0.056** | 0.088 | 0.063 |
| Rain (0/1) | 0.346 | **0.269** | 0.275 | 0.296 |
| Humidity (%) | 10.068 | **9.052** | 9.466 | 10.255 |
| UV index | 0.516 | 0.465 | **0.462** | 0.574 |
| Wind speed (km/h) | 2.979 | **2.740** | 2.977 | 3.730 |
| Wind direction, sine | 0.389 | **0.329** | 0.343 | 0.379 |
| Wind direction, cosine | 0.334 | **0.288** | 0.306 | 0.370 |

Promoted models, all three scores:

| Target | Model | RMSE | MAE | R² |
|---|---|---|---|---|
| AQI | Random Forest | 10.647 | 7.359 | 0.668 |
| Temperature | Random Forest | 0.865 | 0.591 | 0.931 |
| Precipitation | Random Forest | 0.056 | 0.022 | -0.139 |
| Rain | Random Forest | 0.269 | 0.135 | 0.168 |
| Humidity | Random Forest | 9.052 | 5.762 | 0.752 |
| UV index | Prophet | 0.462 | 0.225 | 0.964 |
| Wind speed | Random Forest | 2.740 | 2.141 | 0.632 |
| Wind direction, sine | Random Forest | 0.329 | 0.194 | 0.540 |
| Wind direction, cosine | Random Forest | 0.288 | 0.209 | 0.707 |

What the scores say:

- The promoted model beats the naive baseline on all nine targets, by 4% (temperature) to 22% (rain) in RMSE. The margin is smallest for temperature because Karachi's temperature repeats closely from one day to the next, so "same as yesterday" is already a strong forecast.
- Random Forest wins eight targets. Prophet wins UV index, which is almost purely a daily and seasonal cycle.
- The LSTM is behind the Random Forest on every target and behind the naive baseline on five of nine.
- Rain is the weakest forecast. R² is 0.17 for the rain indicator and negative for the amount in mm: the model is better than "same as yesterday", but for the amount it is still worse than always predicting the average of the window. Rain in Karachi falls in a few short spells, and the hour-by-hour amount 24 hours ahead is close to unpredictable from these features.

A new model replaces the registry model for a target only when it scores a lower RMSE than the current one on the same validation window. In the nine training runs after the first, the new candidate won for between one and six of the nine targets each time, and the registry model was kept for the rest. One change of family came out of this: on 23 Dec the LSTM replaced Prophet for UV index (RMSE 0.455). SHAP values are computed for the Random Forest with `TreeExplainer` and shown per target on the dashboard. A full training run takes about 8 minutes on a GitHub Actions runner.

## 4. Issues and fixes

| Issue | Fix |
|---|---|
| OpenWeather history and UV need a paid plan. | Open-Meteo for the backfill and UV; OpenWeather and AQICN as extra live sources. |
| With one year of history the best model did not beat the naive baseline for temperature, humidity, UV index and the sine of wind direction, and the validation window (October to December) had only 19 rainy hours. | Backfill extended to three years. Every target now beats the baseline and the validation window includes a monsoon. |
| The rain flag used `> 0.1 mm`, but Open-Meteo reports in steps of 0.1 mm, so 1,109 of the 1,699 wet hours in the three years were labelled dry. | Changed to `>= 0.1 mm`. |
| Karachi's UV index peaked at 7.85 in the three years of data, so alert rules starting at 8 could never fire. | Added a "high UV" rule at 6. |
| Model drift at "72-hour RMSE above 1.5 times validation RMSE" flagged 63% of hours inside the validation window itself. | 7-day window and a threshold of 2. See 5.2. |
| Predicting the 24-hour change instead of the value was tried for the Random Forest on the one-year data. It helped wind speed only and hurt AQI. | Not adopted. |
| The Groq models first chosen (`llama-3.3-70b-versatile`, `llama-3.1-8b-instant`) have been shut down. | `openai/gpt-oss-120b` with `openai/gpt-oss-20b` as the second attempt, then a template. |
| OpenWeather's pollutant history answers only for the last three days; older ranges return 504. Its values are also far from Open-Meteo's (see section 1). | No OpenWeather backfill; fusion changed from the mean of the sources to source priority. |
| Hopsworks feature groups default to the Delta format, and its Delta writer has no Windows build, so the pipelines cannot write from a Windows laptop. | The pipelines write from GitHub Actions (Linux), including the first backfill, which is a manual run of the hourly workflow with `days` = 1095. |
| The Hopsworks client (5.3.1) was newer than the free cluster's backend (5.2.5). | Pinned the client to 5.2.5. |
| GitHub's free scheduler does not keep to the cron times. No scheduled run started in the first seven hours after the push; since then the hourly workflow has run every 3 to 10 hours (median 6, three to five runs a day), and the daily training has run about 6 hours late. | Left as is, because no data is lost: each run re-fetches the last two days, so skipped hours are filled in, and each forecast covers the next 24 hours. The schedule was moved from minute 5 to minute 17, away from the busiest part of the hour. |
| A free dashboard host cannot install PyTorch and Prophet comfortably. | The dashboard only reads feature groups (forecasts, metrics and SHAP values are stored there), so it needs neither the models nor those libraries. |

## 5. Agent performance

### 5.1 Alert quality

Twenty agent runs produced one weather hazard each, always the same one: AQI "unhealthy for sensitive groups" (threshold 101), with a forecast peak of 116 to 138. Each run wrote one message per audience, so 60 messages, all worded by the LLM and none by the template. The drift agent added 15 team alerts (see 5.2).

- **Hits and false alarms**: 16 of the 20 runs have a full 24 hours of observations to check against. The observed AQI crossed 101 in all 16, so 16 hits and no false alarms. Over the whole period it was above 101 in 105 of 114 hours.
- **Severity**: right in eight of the 16 checked runs and one level too mild in the other eight. From 19 to 21 Dec the observed AQI peaked at 152 to 165, which is the next tier ("unhealthy", threshold 151), while the forecast peak was 131 to 138. From 21 Dec the observed peak was 112 to 124 and the alert level matched.
- **Misses**: one event. Humidity was above 90% ("oppressive humidity") for four hours on the morning of 21 Dec, while the forecast for those hours was 49 to 57%, so none of the five runs that covered it issued an alert. No other threshold was crossed (temperature 13.5 to 26.9 °C, UV index up to 4.8, wind up to 14 km/h). One hour of 0.2 mm drizzle was not forecast, but that is too little for a rain alert.
- **Repeat alerts**: the first run treated the hazard as new and triggered a weather report. The 19 later runs repeated the same hazard at the same severity and correctly did not trigger another report; the other five reports were the daily ones, one per day.

All six weather reports were written by the LLM. The figures in them match the forecast, but the wording can overstate: the first forecast was 0.1 mm of rain at a 4% chance, and its headline said "Light Rain". The reports also call the highest hourly wind speed a gust.

### 5.2 Drift detection

- **Data drift**: the 7-day mean of each observed variable against its training mean, in training standard deviations, threshold 2. Replayed over the three years of data, it would flag 2.4% of hours, mostly AQI (1.5%), then PM10, pressure and precipitation.
- **Model drift**: forecast RMSE over the last 7 days divided by the validation RMSE of the deployed model, threshold 2. Replayed over the validation window, at least one target is over the threshold in 16% of hours: precipitation 6.6%, sine of wind direction 4.7%, temperature 3.1%, AQI 2.8%, humidity 2.3%, UV index 0.5%, and never for rain, wind speed or the cosine of wind direction. The highest ratio seen is 2.7. So a model-drift retraining can be expected in roughly one week out of six; the 24-hour cooldown keeps it to one run a day.
- A drift event writes a team alert, logs the scores, and dispatches the training workflow, at most once per 24 hours. This was tested by injecting a +25 °C shift: both drift types fired, training was requested on the first check, the next check inside the cooldown only alerted the team, and a check 30 hours later requested training again.
- Live data drift: 240 checks in 20 runs (12 variables each), none over the threshold. The highest score was 1.65, for AQI.
- Live model drift: scored in the 15 runs since 24 forecast hours had observations (from 20 Dec 19:35), and at least one target was over the threshold in every one of them. AQI was over in all 15 (ratio 2.1 to 3.2), humidity and temperature in nine each (2.0 to 2.5), the sine of wind direction in three and the cosine in two (2.0 to 2.1).
- Live response: the first event wrote a team alert and dispatched the training workflow, which started four minutes later. Later events dispatched training again on 21, 23 and 24 Dec, each at least 24 hours after the previous one; the 11 runs in between fell inside the cooldown and only alerted the team. This is the designed behaviour, now seen on the deployed system.
- Retraining did not remove the drift, because the errors were concentrated in a short episode that the model handles badly, not spread over time as they would be with a stale model. On 20 Dec the observed AQI averaged 162 while the forecast averaged 128; from 21 Dec the daily averages are within 10 points of each other. The retrained AQI models score the same on validation as before (10.8 to 11.0): a few days of new data change a model trained on three years very little. The AQI ratio has fallen from 3.2 to 2.1 and will stay above the threshold until 19 and 20 Dec leave the 7-day window; humidity and temperature are already back under it.
- Forecast error over the 114 scored hours, with the validation RMSE in brackets: AQI 22.5 (10.6), humidity 17.4% (9.1), temperature 1.8 °C (0.9), wind speed 2.4 km/h (2.7), UV index 0.14 (0.46), rain probability 0.09 (0.27).

Live drift events are listed on the Drift tab of the dashboard.

### 5.3 LLM call failures

Twenty-six LLM calls were made in the 20 runs: 20 by the alert agent and six by the report agent. All 26 succeeded on the first model (`openai/gpt-oss-120b`), so the second model and the template were never needed and the failure log is empty. Latency was 0.5 to 1.7 seconds, median 0.8.

One of the 31 workflow runs on GitHub Actions failed: the scheduled run of 22 Dec 16:37. All four agents had finished and their forecast, alerts and drift checks were stored. The last step, writing the run's LLM call log, then raised a storage error inside Hopsworks ("HdfsObjectStore error: failed to open file") while reading the table back after the write. The call log row for that run is present, so nothing was lost, and the next scheduled run succeeded. Because the error came after the agents had returned, it is not an agent failure and the failure log stayed empty.

Design: every attempt is logged with its prompt, response, latency and status. A call that errors, times out, or returns output that fails validation (the alert agent requires JSON with a message for each hazard and audience) counts as failed and the next model is tried; if both fail, the agent uses a fixed template, so a run never ends without alerts or a report. An agent that raises an exception is also written to the failure log. The fallback path has only been exercised locally: in a run without a Groq key all calls failed as expected, and the template produced the alerts and the report.
