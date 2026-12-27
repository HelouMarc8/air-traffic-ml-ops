# Reproduce the project with Docker

From a fresh clone to a running forecast, with the same model scores as the rest of the team. Allow
about 10 minutes, mostly downloads. You don't need Python, uv or Java.

**You need:** Git, Docker with Compose (Docker Desktop includes it) with at least 4 GB of memory,
about 10 GB of free disk, and ports 5001 and 8000 free.

## 1. Get the code

```bash
git clone https://github.com/HelouMarc8/Air-Traffic--ML-Ops.git
cd Air-Traffic--ML-Ops
```

Run every command below from this folder.

## 2. Get the data

The raw snapshots are not in Git. Download them from the team's shared folder:

**Shared folder:** <link to the shared folder>

Put the 929 `opensky_fr_*.json` files directly in a folder named `opensky_dataset/` at the root of
the project, not in a subfolder. No OpenSky account or credentials are needed.

## 3. Build the image and prepare the data

```bash
docker compose build forecast
docker compose run --rm curate
```

The last line must show this content hash, which means you have the same data as the team:

```
Content sha256 9522e304b608cc830e9c976e7375845465a46398457a9d266d2f2046d2b8db7c
```

If it differs, files are missing or extra. The line above it should say `Curated 929 snapshots`.

## 4. Start the services and train

```bash
docker compose up -d
docker compose run --rm train
```

Training takes about a minute. Long `No FileSystem for scheme "mlflow-artifacts"` errors are
harmless. Look for these results (the run IDs will differ):

```
Train rows: 184, validation rows: 46
persistence      MAE 30.2
linear_regression MAE 27.3
random_forest    MAE 23.0
gbt              MAE 26.7
Best model: random_forest, registered as airborne-forecaster v1 @candidate
```

## 5. Get a forecast

Wait about 10 seconds for the service to load the model, then:

```bash
curl http://127.0.0.1:8000/forecast
```

Check that `current_airborne` is about 556.3 and `forecast_airborne` about 537.6. `"stale": true` is
expected: the data ends on 20 December 2026.

You can also open:

- http://127.0.0.1:8000/docs to try the API in the browser;
- http://127.0.0.1:5001 to see the training runs and the registered model in MLflow.

## 6. Stop

```bash
docker compose down       # keeps the trained model for next time
docker compose down -v    # also deletes the MLflow runs and models
```

Next time, `docker compose up -d` is enough.

## If something goes wrong

| Problem | What to do |
|---|---|
| `/forecast` returns 503, "The model is not loaded yet" | Run step 4, then wait 10 seconds. `curl http://127.0.0.1:8000/health` shows the reason. |
| `/forecast` returns 503, "No curated series yet" | Run `docker compose run --rm curate`. |
| `No opensky_fr_*.json files in /raw` | The files are not directly inside `opensky_dataset/`. |
| "port is already allocated", or the wrong model answers | Something else uses the port, often an MLflow or forecast service started without Docker. Stop it, or start with other ports: `MLFLOW_PORT=5002 FORECAST_PORT=8001 docker compose up -d`. |
| Training or the service stops with exit code 137 | Docker ran out of memory. Raise its limit in Docker Desktop, under Settings, Resources. |
| You changed the code | `docker compose up -d --build`, then train again if needed. |
| You trained a new model | `docker compose restart forecast` loads it. |

To work on the code without Docker, see the [README](../README.md).
