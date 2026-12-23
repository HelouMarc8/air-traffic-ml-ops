# Test contract

What the code must accept, reject and return. The TP04 tests check these rules, which come from
sections 2 and 4 of the [project plan](initial-project-plan.md). The application code is not in
this repository yet: rules marked **(to agree)** are proposals its authors should confirm.

The model forecasts the number of airborne aircraft over Paris 30 minutes ahead, from counts in
5-minute windows.

## Input: aircraft positions

| Topic | Rule |
|---|---|
| Shape | One OpenSky state is an array of 17 fields and becomes one typed row. |
| Required | `icao24`, `time_position`, `on_ground` and the snapshot time. A row missing one is rejected with an error or a counted drop, never filled in silently **(to agree)**. |
| Optional | `callsign` and altitude may be `null`. The row is kept and the value stays `null`, not `0` or `""`. |
| Numbers | Times are whole Unix seconds in UTC. Altitude is a decimal number in metres. Text that is not a number is an error, not a silent `null` **(to agree)**. |
| Stale | A position 61 s older than its snapshot is dropped; 59 s is kept. Exactly 60 s is kept **(to agree)**. |
| Duplicates | The same `(icao24, time_position)` in two snapshots counts once. |
| Ground | `on_ground = true` is not counted as airborne. |

## Input: model features

| Topic | Rule |
|---|---|
| Required | Current count, lags, rolling statistics and the hour in Paris. The exact column names are **(to agree)**. A missing column raises an error that names it. |
| Excluded | The target (the count 6 windows ahead) and the window timestamp used as row identifier are never features. |
| No future data | Features for window *t* use only windows up to *t*. |
| Gaps | A row whose lag windows are missing is dropped. Lags follow the clock, not the row position. |
| Paris time | On 29 March 2026, 00:55 UTC is hour 1 and 01:00 UTC is hour 3. |

## Output: forecast

- One input row gives exactly one forecast row, for the window 30 minutes later.
- The forecast is a finite number.
- The service sends one message per 5 minutes with the fields the dashboard reads. The field
  names are **(to agree)**.
- Forecasting only loads the model; it never refits it.
- A saved and reloaded `PipelineModel` gives the same forecasts for the same input.

## Four defects the tests must detect

Each one leaves the program running normally, so "it runs" would not reveal it.

| # | Defect | What goes wrong | Check that fails |
|---|---|---|---|
| 1 | The 60 s stale filter is removed | Aircraft that have left are still counted | A 61 s old position must be dropped |
| 2 | Deduplication is removed | One aircraft seen in two snapshots counts twice | Two identical positions must count as 1 |
| 3 | Lags use the previous row instead of the previous 5 minutes | After a collection gap, the model gets an old count as if it were recent | A series with a missing window must not produce a row with a wrong lag |
| 4 | The target is shifted by 5 windows instead of 6 | The model forecasts 25 minutes ahead while the dashboard says 30 | On a known series, the target must equal the count exactly 6 windows later |

Defect 1 is the one planned for the regression demo.

## Where the tests go

| File | Covers |
|---|---|
| `tests/conftest.py` | Shared Spark session and small synthetic data |
| `tests/test_input_contract.py` | Parsing, stale, duplicate and ground rules |
| `tests/test_features.py` | Target, lags, gaps and Paris time |
| `tests/test_prediction.py` | Forecast output |
| `tests/test_persistence.py` | Save and reload |

Tests use synthetic data only: no Kafka, OpenSky or MLflow server. They import the code through
the project environment, without absolute paths or `sys.path` changes.
