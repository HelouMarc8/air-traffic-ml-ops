# CI, Security and Containers Plan

Detailed plan for sections 5 (CI and security, TP05) and 7 (Containers) of
[initial-project-plan.md](initial-project-plan.md). Tick the boxes as you go.

**Starting point:** this repo holds only `README.md` and the project plan; no application code
exists yet. The pipeline therefore has to pass on a nearly empty repo now and grow as `ml/`,
`dashboard/` and the other services are written, which is why it is split into phases.

## Phase A: works now, before any app code

### 1. Project skeleton

Just enough for CI to have something to run.

- [x] One root `pyproject.toml` with `uv.lock`, Python 3.12. Dependency groups:
  - `dev`: ruff, pytest, pytest-cov, pip-audit, pre-commit
  - `ml`: `pyspark==4.0.3` (other packages added as the code is written)
  - `dashboard`: empty for now, filled in when the dashboard is written
- [x] Ruff, pytest and coverage settings in `pyproject.toml`.
- [x] `tests/test_smoke.py`: one placeholder test, deleted once real tests exist.
- [x] `.gitignore` from the project plan: `.venv/`, `.env`, `mlflow.db`, `mlartifacts/`,
      `data/`, exported datasets.

### 2. `.github/workflows/ci.yml`

- [x] Runs on `pull_request` and on `push` to `main`. Top-level `permissions: contents: read`.
- [x] New pushes to a branch cancel its older runs (`concurrency`, `cancel-in-progress`).
- [x] Every action pinned to a commit SHA, with the version in a comment.

| Job | Steps |
|---|---|
| `lint` | checkout → setup-uv → `uv sync --locked` → `ruff check` → `ruff format --check` |
| `test` | checkout → setup-java (Temurin 17) → setup-uv → `uv sync --locked --all-groups` → `pytest --cov` (coverage report saved as an artifact) |
| `audit` | `uv sync --locked --all-groups` → `uv run --locked pip-audit` |
| `secrets` | fresh checkout → download a pinned Gitleaks release → check its SHA-256 → `gitleaks dir --redact --exit-code 1 .` |

The jobs are independent and run in parallel, so a lint failure does not hide a failing test.

### 3. `.github/dependabot.yml`

- [x] `uv` entry for `/`, ignoring minor and major pyspark updates so it stays on the version
      the `spark/` jobs use.
- [x] `github-actions` entry, which keeps the SHA pins up to date.
- [x] `docker` entry for the base images (added in Phase B).
- [x] All weekly, with minor and patch updates grouped to keep the number of PRs down.

### 4. Local safeguards

- [x] `.pre-commit-config.yaml` with Ruff pinned to the same version as the `dev` group, plus
      Gitleaks.
- [x] Run `gitleaks git` once locally over the **full history** of this repo. The OpenSky client
      secret and InfluxDB token must never be committed; if one was, rotate it.
      Result (2026-12-13, Gitleaks 8.30.1): 1 commit scanned, no leaks found.

### 5. Branch protection on `main`

Needs the repo admin.

- [ ] PRs only.
- [ ] All CI jobs must pass before merging.

## Phase B: containers (once `ml/` and `dashboard/` exist)

### 6. `docker/dashboard.Dockerfile`

- [ ] Multi-stage build. The build stage copies the `uv` binary from a pinned
      `ghcr.io/astral-sh/uv` image and runs `uv sync --locked --no-dev --group dashboard`.
- [ ] Runtime stage is `python:3.12-slim`, pinned by digest. It runs the app as a non-root
      user and has a `HEALTHCHECK`.

### 7. `docker/forecast.Dockerfile`

- [ ] Same pattern, but the runtime also needs Java 17 for local-mode pyspark. Use
      `openjdk-17-jre-headless` from Debian on top of `python:3.12-slim`, so both images share
      one base family. The alternative is an `eclipse-temurin:17-jre` base with Python added.
- [ ] The model is mounted at runtime (or loaded from MLflow), never built into the image.

### 8. Files around the images

- [ ] `.dockerignore`: keeps `.git`, `.venv`, `data/`, `.env` and `mlartifacts/` out of the
      build context.
- [ ] `compose.yml` runs forecast, dashboard and optionally the MLflow server on port 5001.

### 9. New CI job `containers`

- [x] Build the project image with Buildx and the GitHub Actions cache. It is only loaded into
      the runner, not pushed.
- [x] Scan it with Trivy, installed like Gitleaks (pinned binary plus checksum) rather than
      through `trivy-action`. Both scanners are then handled one way, with no third-party
      action to trust.
- [x] Fail on `CRITICAL,HIGH` findings that have a fix available (`--ignore-unfixed`), except in
      the jars bundled with PySpark 4.0.x, which cannot be upgraded separately.
- [x] Save the scan table as an artifact for the summary report. It lists the PySpark jars too.
- [x] Accepted findings carry a reason and a date. The PySpark jars are skipped as one folder in
      `ci.yml`; any single finding accepted later goes in `.trivyignore`.
- [x] Run `hadolint` on the Dockerfile.

## Phase C: evidence for the report

- [ ] Red/green PR demo: remove the 60 s stale filter, show CI failing, restore it, show it
      passing. Save both run links.
- [ ] Record every pip-audit and Trivy finding and its fix (for `reports/mlops_summary.md`).
- [ ] Add the Dependabot review procedure to that report: who merges, and what CI has to show
      first.

## Dependency audit findings

Every advisory pip-audit reports is either fixed by upgrading, or accepted with an
`--ignore-vuln` flag in the `audit` job of `.github/workflows/ci.yml` (and the matching command
in the README). An accepted finding is listed here with the reason and the condition for removing
it. Remove the flag as soon as that condition is met.

| Found | Package | Advisory | Severity | Status |
|---|---|---|---|---|
| 2026-12-23 | pillow 13.0.0 | CVE-2026-137940 (GHSA-rr9w-vmjp-9cg9) | Moderate | Accepted, no fixed release |

### CVE-2026-137940: Pillow ImageMath division crash

- **What it is:** Pillow's `ImageMath` integer divide and modulo check for a zero divisor but
  not for `INT32_MIN` divided by `-1`. That overflows and kills the process with a hardware
  exception. A crafted 32-bit TIFF can supply the `INT32_MIN` pixel. It is a crash (denial of
  service), with no data read or written; the attacker needs the application to open their
  file and run that operation.
- **Affected versions:** every release up to 13.0.0, the latest. The fix is merged upstream
  (python-pillow/Pillow#10641) but not yet released, so there is nothing to upgrade to.
- **How it reaches us:** only through matplotlib, which `mlflow` (group `ml`) and the
  `notebooks` group use. None of our code imports Pillow. matplotlib uses Pillow to read and
  save images, not `ImageMath`, and nothing in the project opens TIFF files from outside.
- **Why it is accepted:** the vulnerable function is never called, and the alternative
  (dropping MLflow or matplotlib) is not an option.
- **First seen:** CI run on `main` after merging PR #7 (2026-12-23); it also failed Dependabot's
  PR #8.
- **Remove when:** a Pillow release after 13.0.0 is out. Then run
  `uv lock --upgrade-package pillow`, check `uv run --locked pip-audit --strict` passes
  without the flag, and delete the `--ignore-vuln CVE-2026-137940` flag from CI and the README.

## Open decisions

1. **One root project or one per directory?** Proposed: one root project with dependency
   groups. One lockfile, one Dependabot entry, simpler CI, and the Dockerfiles still install
   only their own group. Per-directory projects match the project plan's wording but double
   the setup.
2. **Push images to GHCR?** Proposed: no. The project is laptop-only, and pushing needs
   `packages: write`. CI only builds and scans.
3. **Trivy threshold:** fail on fixable CRITICAL and HIGH findings, or report only if the brief
   just asks for a scan.
