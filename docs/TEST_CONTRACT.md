# Test contract

What the code must accept, reject and return. The tests check these rules, which started from
sections 2 and 4 of the [project plan](initial-project-plan.md) and now describe the code in
`airspace/`. A rule without a test is marked **(no test yet)**.

The model forecasts the number of airborne aircraft over Paris 30 minutes ahead, from counts in
15-minute buckets. Buckets start at :00, :15, :30 and :45 UTC.

## Input: aircraft positions

| Topic | Rule |
|---|---|
| Shape | One OpenSky state is an array of 17 fields and becomes one typed row. Arrays with 16 or 18 fields are also accepted. |
| Required | `icao24`, `time_position`, `on_ground` and the snapshot time. A state without `time_position` is not counted. Nor is one without `on_ground` **(no test yet)**. |
| Optional | `callsign` and altitude may be `null`. The row is kept and the value stays `null`, not `0` or `""`. A blank callsign becomes `null`. |
| Numbers | Times are whole Unix seconds in UTC. Altitude is a decimal number in metres. A value of the wrong type becomes `null`, not an error **(no test yet)**. |
| Stale | A position more than 60 s older than its snapshot is dropped: 60 s is kept, 61 s is dropped. |
| Duplicates | An aircraft counts once per snapshot, even if it is listed twice or the snapshot is in two files. An aircraft seen in two snapshots counts in both, because each snapshot is a separate count. |
| Ground | `on_ground = true` is not counted as airborne. |

## Input: airborne series

| Topic | Rule |
|---|---|
| Value | The count of a bucket is the average of its snapshot counts. |
| No aircraft | A snapshot without aircraft counts as 0. |
| No snapshot | A bucket without any snapshot stays in the series with a `null` count, not 0. |
| No input | If there are no snapshots at all, the curation step stops with a clear error. |
| Repeatable | The same input gives the same output content. A manifest records the SHA-256 of the inputs and the output. |

## Input: model features

| Topic | Rule |
|---|---|
| Required | `current`, `lag_1` to `lag_4`, `diff_1`, `diff_2`, `tod_sin` and `tod_cos`. A missing column raises an error that names it. A `null` feature is an error, not a guess. |
| Excluded | The target (the count 2 buckets ahead), the change to it, and the bucket start time are never features **(no test yet)**. |
| No future data | Features for bucket *t* use only buckets up to *t*. The test period starts at or after the last training target. |
| Gaps | A row whose lag or target bucket is missing is dropped, never filled in. Lags follow the clock, not the row position. |
| Paris time | `tod_sin` and `tod_cos` use the time of day in Paris, including the change to summer time **(no test yet)**. |

## Choosing the model

The candidate with the lowest error is kept, but only if it is strictly better than persistence
(forecasting "same count as now"). Otherwise no model is chosen.

## Output: forecast

- One input row gives exactly one forecast, for the bucket 30 minutes later.
- The forecast is a finite number.
- A saved and reloaded pipeline gives the same forecasts for the same input.

## Output: forecast service

- The service loads the registry version behind the alias. It never trains or refits
  **(no test yet)**.
- `/health` answers 503 until the model is loaded, then 200 with the model name, version and run
  id. If the first load fails, the service tries again until it succeeds.
- `/forecast` starts from the latest bucket with a full hour of history. It returns
  `based_on_bucket`, `forecast_for`, `horizon_minutes`, `current_airborne`, `forecast_airborne`,
  `data_age_minutes`, `stale` and `model`.
- `stale` is true when the data is more than 45 minutes old. The limit can be changed with
  `FORECAST_STALE_MINUTES`.
- `/forecast` answers 503 when the model is not loaded, there is no curated series, or no bucket
  has a full hour of history.

## Four defects the tests must detect

Each one leaves the program running normally, so "it runs" would not reveal it.

| # | Defect | What goes wrong | Test that fails |
|---|---|---|---|
| 1 | The 60 s stale filter is removed | Aircraft that have left are still counted | `test_stale_positions_are_dropped` |
| 2 | Deduplication within a snapshot is removed | One aircraft listed twice counts as two | `test_aircraft_listed_twice_in_one_snapshot_counts_once` |
| 3 | Lags use the previous row with data instead of the previous 15 minutes | After a collection gap, the model gets an old count as if it were recent | `test_gap_removes_every_row_that_would_use_it` |
| 4 | The target is shifted by 1 bucket instead of 2 | The model forecasts 15 minutes ahead while the service says 30 | `test_target_is_30_minutes_ahead` |

Defect 1 is the one planned for the regression demo.

## Where the tests are

| File | Covers |
|---|---|
| `tests/conftest.py` | Shared Spark session, and the skip for Windows PCs where Spark cannot write files |
| `tests/test_smoke.py` | Spark starts locally |
| `tests/test_curate.py` | Parsing, stale, duplicate and ground rules, and the airborne series |
| `tests/test_train.py` | Target, gaps, train/test split and choice of model |
| `tests/test_forecast_contract.py` | Missing and `null` features, forecast output, save and reload |
| `tests/test_serve.py` | `/health` and `/forecast` answers |
| `tests/test_serve_loading.py` | Loading from the registry, retry and the limit for old data |

Tests use synthetic data only: no OpenSky, Kafka or MLflow server. They import the code through
the project environment, without absolute paths or `sys.path` changes.
