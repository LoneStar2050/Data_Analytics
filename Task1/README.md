# Task 1 - Cyclone sensor analysis

One script, `task1_analysis.py`, does everything from reading the Excel file to writing the CSVs and plots.

## Running it

```
pip install -r requirements.txt
python task1_analysis.py                     # reads data/data.xlsx
python task1_analysis.py path/to/other.xlsx  # or point it somewhere else
```

First run takes about 2.5 minutes (1.5 of that is pandas reading the xlsx; the script saves a pickle next to
it so later runs take under a minute). Seeds are fixed so the outputs are the same every run.
Tested on Python 3.13, pandas 3.0, scikit-learn 1.9.

## Files

| File | Contents |
|---|---|
| `task1_analysis.py` | the code |
| `data/data.xlsx` | dataset as provided |
| `shutdown_periods.csv` | one row per shutdown: start, end, duration (h), lowest inlet temp, cold/hot stop |
| `clusters_summary.csv` | one row per operating state: description, share of time, episode counts and durations, mean/std/p05/p50/p95 of each sensor |
| `anomalous_periods.csv` | one row per anomalous event: start, end, duration, state (and state before/after), top 3 variables with direction, hours to next shutdown |
| `forecasts.csv` | actual vs predicted inlet gas temp on the test period (one 12-step forecast per hour, three models) |
| `forecast_metrics.csv` | RMSE / MAE per model and regime |
| `selected_anomalies.csv` | the five events discussed in section 4 |
| `summary_statistics.csv`, `correlation_matrix.csv` | EDA tables |
| `state_share_by_year.csv`, `anomaly_rate_by_state.csv` | small tables used in section 6 |
| `cleaned_labelled_data.csv.gz` | cleaned 5-min series with `imputed`, `shutdown` and `state` columns |
| `plots/` | figures, numbered in the order of the analysis |

## 1. Data preparation

Raw file: 377,719 rows, 2017-01-01 to 2020-08-07 (3.6 years, not exactly 3).

What was wrong with it and what I did:

- **Text in numeric columns** (8,195 cells): `Not Connect`, `I/O Timeout`, `Configure`, `Scan Timeout`,
  `Comm Fail`, `Unit Down`. These are historian status messages, set to NaN.
- **Missing timestamps** (861): 31 Dec is missing in 2017, 2018 and 2019. Reindexed to a strict 5-minute grid
  -> 378,580 rows.
- **Impossible values** (14,445 cells): temperatures above 1200 (the thermocouples clip at 1375), negative
  temperatures, drafts above +60, and material temp reading exactly 0. Most of these are the material probe
  showing 0 while the plant is cold, which is why that column ends up with the most missing data (4.5%).
- **Frozen tags** (6,621 cells): the same value repeated 6+ times while the fan is running. Real signals here
  are noisy so this only happens when a transmitter hangs. Not applied when the plant is stopped, flat lines
  are normal then.
- **Single-sample spikes** (6,605 cells): more than 6 robust sigmas from the 1-hour rolling median with normal
  neighbours on both sides.
- **Filling**: gaps up to 30 minutes are time-interpolated (11,150 cells). Longer gaps stay NaN and are
  skipped by clustering, anomaly detection and forecasting.

The sensors are almost perfectly correlated over the full record (|r| 0.87-0.99) but that is just the
running/stopped bimodality. Inside the running state the relationships are much weaker.
Plots `01`-`04`.

## 2. Shutdowns

Running means hot gas **and** suction: 30-minute rolling median of inlet gas temp >= 700 and inlet draft <= -50.
Anything else is down. Temperature alone is not enough because the cyclone stays above 700 for an hour or two
after the fan stops, and draft alone misses the times the fan runs on a cold plant. A restart that lasts
less than 1 hour is treated as part of the same stoppage, and dips shorter than 30 minutes are not counted
as shutdowns (they show up as anomalies instead).

**131 shutdowns, 6,894 hours (287 days) of downtime = 21.9% of the record.**

| Year | Events | Downtime (h) |
|---|---|---|
| 2017 | 39 | 1,538 |
| 2018 | 55 | 1,388 |
| 2019 | 28 | 2,951 |
| 2020 (to 7 Aug) | 9 | 1,016 |

- 54 stops are under 2 hours, 49 are between 2 and 24 hours, 28 are longer than a day.
- Those 28 long stops are 95% of all downtime. The longest is 42 days (14 Sep - 26 Oct 2019).
- 25 stops cooled below 200 C (median 121 h). The other 106 are hot stops with a median of 2 h.

Plots `05_shutdowns_2019.png` and `05_shutdowns_2018.png`.

## 3. Operating states

Active data only (292,435 rows have complete features). Features: 1-hour rolling mean of the six sensors, temperature drop inlet->outlet,
material minus outlet gas temp, pressure drop inlet->outlet and cone->outlet, 1-hour rolling std of inlet
temp / inlet draft / cone draft, and the 1-hour change of inlet temp and inlet draft. Standardised, KMeans.

I cluster on 1-hour means because clustering raw 5-minute points gave states that flipped every 10 minutes.
Labels then go through a 35-minute majority vote.

k: silhouette is low everywhere (0.16-0.22) and peaks at k=4, see `06_choose_k.png`. Low silhouette is expected,
the plant moves smoothly between load levels and does not sit in separate blobs. At k=5 the extra cluster
was just a split of one load level, so I kept 4.

| State | Share of active time | Inlet T | Outlet T | Material T | Inlet draft | Outlet draft | Episodes | Median / mean episode |
|---|---|---|---|---|---|---|---|---|
| High load | 53.0% | 898 | 894 | 929 | -197 | -252 | 962 | 165 min / 13.4 h |
| Normal load | 40.4% | 885 | 875 | 920 | -159 | -197 | 1,066 | 125 min / 9.2 h |
| Degraded (cold outlet) | 4.6% | 897 | 737 | 940 | -186 | -241 | 116 | 163 min / 9.6 h |
| Startup/Unstable | 2.1% | 900 | 862 | 916 | -118 | -146 | 396 | 75 min / 1.3 h |

- **High load**: strongest suction, hottest steady gas, outlet only ~4 C below inlet.
- **Normal load**: about 20% less draft and ~13 C cooler. This was the usual state in 2017.
- **Degraded (cold outlet)**: draft and inlet temp look like High load but the outlet gas reads ~160 C below
  the inlet. Either false air is getting in between the two measurement points or the outlet thermocouple is
  reading low. Only seen Mar-May 2018, Feb-Mar 2019 and a few days in Sep 2018 / Nov 2019.
- **Startup/Unstable**: weak suction and 1-hour std of 52 C on inlet temp and 32 on draft (3x and 5x the
  steady states). Mostly the first hour after a restart and the last hour before a stop.

"Load" here means draft level. There is no feed rate or fan speed in the data so that is the best proxy I have.
Percentiles are in `clusters_summary.csv`. Plots `07`-`09`.

## 4. Contextual anomalies

One Isolation Forest per state (200 trees, contamination 1%) on the instantaneous version of the same
features (raw values and 15-minute changes instead of 1-hour means). Fitting per state means a draft of
-120 is fine in Startup/Unstable but flagged in High load.

Flagged points less than 15 minutes apart are merged into one event, single-point events are dropped.
"Implicated variables" are the three features with the largest robust z-score (median/MAD of that state)
over the flagged points.

**502 events** from 2,919 flagged points, median length 25 minutes, 309 hours in total. The lead variable is
draft variability (`inlet_draft_std1h`) in 245 of them.

### Five events in detail

| # | When | State | What the data shows | Hypothesis |
|---|---|---|---|---|
| 77 | 2017-12-08 23:00, 170 min | Normal load (straight after Startup) | Restart after an 11-day stop: draft comes on at 22:00 and overshoots to -200 on the cone while inlet gas peaks above 1000. At 01:00 draft steps back to about -130 and temperatures settle at 830-850 | Aggressive restart. Fan and firing were pushed past the steady set-point to recover temperature, then cut back. No stop followed (next one 92 h later) |
| 358 | 2019-02-17 06:35, 13 h | Normal load | Draft weakens in steps from -220 at 02:00 to -100 at 05:00 and bottoms out at -60 around 10:00. From 06:30 material temp swings between 850 and 1050 every few samples and inlet gas follows. Draft recovers to -110 by 14:00 but the swings continue | Loss of gas flow while firing continues. Too gradual for a fan trip, more like build-up restricting the gas path or the damper being throttled. With less gas the material is heated unevenly, hence the swings |
| 289 | 2018-09-03 08:50, 2 h | High load | Inlet and material temp oscillate by ~150 C with a period of 30-40 minutes, and the drafts oscillate in step with them. Starts right after draft was raised from -150 to -200 | Looks like a control loop hunting (draft and firing chasing each other) after a load increase, or feed arriving in surges |
| 465 | 2019-12-25 05:50, 5 h | Normal load | Morning after a 26-day stop. Material temp, which had drifted down to ~730, jumps to 1050 around 05:00, inlet gas runs at 1000-1090, but draft is only about -100. Temperatures fall back to ~900 exactly when draft is raised to -200 around 10:30-11:00 | Feed and firing were brought up before the fan. Heat input was too high for the gas flow, so the cyclone ran 100-150 C hot for five hours |
| 149 | 2018-04-28 13:50, 100 min | Degraded (cold outlet) | Draft collapses from -170 to -40 in one sample just before noon (counted as a 2-hour stop), material temp shoots to 1180. The event is the recovery, draft ramping back to -220. Outlet gas temp is a flat line near 620 throughout and does not react to any of it | Sudden loss of draft (fan trip or blockage) followed by a ramp back. Separately, the outlet thermocouple is clearly not responding, which says the "cold outlet" state is at least partly an instrument fault |

Plots `10_anomaly_<n>_id<id>.png` show each one with 6 hours either side and the state strip underneath.
These are hypotheses from six sensors. I have no operator or maintenance logs to confirm them.

## 5. Forecasting inlet gas temp, 12 steps (1 hour) ahead

- Chronological split, first 80% train, last 20% test (test starts 2019-11-29), with a 1-hour hole between them.
- Features at forecast time: 11 lags of inlet temp covering the last 2 hours, 1-hour mean and std, 30-minute
  slope, current value and 30-minute change of the other five sensors, shutdown flag.
- Models: persistence (last value), ridge (multi-output), gradient boosting (`HistGradientBoostingRegressor`,
  one model per step, predicting the change from the current value).

All 12 steps, all 71,700 test origins:

| Model | RMSE | MAE |
|---|---|---|
| Persistence | 18.33 | 10.85 |
| Ridge | 15.93 | 9.56 |
| Gradient boosting | **14.60** | **8.50** |

RMSE / MAE by regime:

| Subset | Persistence | Ridge | Gradient boosting |
|---|---|---|---|
| Running | 20.10 / 13.93 | 16.79 / 11.50 | 15.83 / 10.88 |
| Shut down | 12.45 / 2.64 | 13.35 / 4.37 | 10.65 / 2.15 |
| Temperature moves > 50 C within the hour (2.8% of windows) | 60.74 / 46.24 | 53.01 / 37.53 | 44.85 / 30.16 |

Gradient boosting is 20% better than persistence on RMSE overall. It goes from 12.3 at 5 minutes to 16.4 at
60 minutes; persistence goes from 15.8 to 20.4.

What makes this hard:

- **Noise floor.** While running, the signal has ~15 C of sample-to-sample noise. Persistence copies that
  noise into all 12 steps. Most of the gain from the models is simply predicting a smoothed level.
- **Shutdowns and restarts.** Errors are 3-4x larger when the temperature is moving. Cool-down is smooth and
  the boosting model learns it (see `12_forecast_example.png`), but the moment a trip or restart happens is
  an operator action and nothing in the six sensors announces it an hour ahead.
- **Regime change.** Ridge is worse than persistence during shutdown because one linear model has to cover
  30 C and 900 C. Trees handle that split naturally.
- **Non-stationarity.** The draft level drifted a lot between 2017 and 2020 (section 6), so the test period sits
  in a regime the training data only partly covers. In production I would retrain on a rolling window.

Plots `11`-`13`.

## 6. Insights

1. **Downtime is a few long outages, not many short trips.** 28 of 131 stops are longer than a day and they
   are 95% of the 6,894 down hours. 2019 lost 34% of the year. The 54 stops under 2 hours hardly matter for
   availability.
2. **Stops are often preceded by a warning.** 40% of shutdowns have an anomaly event in the 2 hours before them.
   A random 2-hour window of running time has one only 5% of the time. The reverse is weaker: only 11% of
   anomaly events are followed by a stop within 2 hours, so an anomaly alone is not a trip predictor.
3. **Startup/Unstable is the risky state.** 2.1% of running time but the highest anomaly rate (27.8 events per
   1000 h against 19-22 for the steady states), and it is the dominant state before 14 of the 131 stops.
   Anomalies #77 and #465 are both badly sequenced restarts.
4. **The operating point moved.** In 2017, 73% of the time was Normal load (inlet draft about -160). In 2020,
   76% was High load (-207), with inlet temp only 16 C higher. Either throughput went up or the system needs more
   suction for the same flow (build-up, leakage). Worth checking against production figures.
5. **The outlet thermocouple needs looking at.** The cold-outlet state is 4.6% of running time, comes in blocks
   of weeks, and in event #149 the reading is a flat line while everything else swings. It also makes the
   anomaly and forecast features less reliable in those periods.

## Recommendations

- Alert when 1-hour std of inlet draft is above ~15 (normal is 5-6) for more than 15 minutes in a steady state.
  That is the lead variable in half of the anomalies.
- Alert when inlet minus outlet gas temp stays above 80 C for an hour: check the outlet thermocouple, then look for
  false air.
- Restart interlock or checklist: do not bring feed/firing up until inlet draft is below about -150. Both bad
  restarts above had heat before draft.
- Log draft at fixed fan speed over time (needs fan speed/damper position) to separate "higher load" from
  "more resistance".
- Data to add: feed rate, fan speed/current, damper position, fuel rate and shutdown reason codes. With reason
  codes the long outages could be split into planned and unplanned, which changes what is worth predicting.
- Forecasting: use the boosting model for the steady state and treat startup/shutdown as a separate mode.
  Retrain monthly.
