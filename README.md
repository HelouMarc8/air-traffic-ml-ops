# Air-Traffic--ML-Ops
Air Traffic Predictor.

## Development

Requirements: [uv](https://docs.astral.sh/uv/) and Java 17 (pyspark runs in local mode).

```bash
uv sync --locked --all-groups     # create .venv from uv.lock (Python 3.12)
uv run pre-commit install         # Ruff + Gitleaks on every commit
```

Run the same checks as CI:

```bash
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked pytest --cov
uv run --locked pip-audit
```

CI (`.github/workflows/ci.yml`) runs lint, tests, the dependency audit and a Gitleaks secret
scan on every pull request and push to `main`. See [docs/CI_SECURITY_PLAN.md](docs/CI_SECURITY_PLAN.md).
