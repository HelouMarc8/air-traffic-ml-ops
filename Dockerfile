# One image for the forecast service (default command) and for training:
#   python -m airspace.serve | python -m airspace.train
# The model is not in the image: the service downloads it from the MLflow registry at startup.
# Base images are pinned by digest; the uv version matches .github/workflows/ci.yml.

FROM ghcr.io/astral-sh/uv:0.14.0@sha256:63f073253f2826c7776cfd6072c08003422c4ada0ed87c7edc734ad2358f2c7f AS uv

FROM python:3.12-slim-bookworm@sha256:632b142d1919e68b62ff253ce73cec78dc0ea7ae7809f096f50e36311ac3d0b2 AS build
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-cache --no-dev --group ml --group serve

FROM python:3.12-slim-bookworm@sha256:632b142d1919e68b62ff253ce73cec78dc0ea7ae7809f096f50e36311ac3d0b2
# Spark needs Java 17, and its launch scripts call ps (procps).
# Versions are not pinned: Debian drops old ones, so a pin would soon break the build.
# hadolint ignore=DL3008
RUN apt-get update \
    && apt-get install -y --no-install-recommends openjdk-17-jre-headless procps \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --uid 10001 --create-home app
WORKDIR /app
COPY --from=build /app/.venv ./.venv
COPY airspace ./airspace
# There is no git in the image, and MLflow (through GitPython) would warn about it.
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    GIT_PYTHON_REFRESH=quiet \
    DATA_DIR=/data \
    HOST=0.0.0.0 \
    PORT=8000
# Without a .git folder MLflow cannot find the commit, so the build passes it and MLflow adds it
# to every run as the usual tag. Last, because it changes with every commit.
ARG GIT_COMMIT=unknown
ENV MLFLOW_RUN_CONTEXT="{\"mlflow.source.git.commit\": \"${GIT_COMMIT}\"}"
USER 10001
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=5s --start-period=60s --retries=3 \
    CMD ["python", "-c", "import os, urllib.request as r; r.urlopen('http://127.0.0.1:' + os.environ['PORT'] + '/health', timeout=4)"]
CMD ["python", "-m", "airspace.serve"]
