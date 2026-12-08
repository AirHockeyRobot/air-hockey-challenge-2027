# Install dependencies from the project's uv.lock.
# https://docs.astral.sh/uv/guides/integration/docker/
ARG BASE_IMAGE=ghcr.io/astral-sh/uv:python3.11-bookworm-slim@sha256:4f5d923c9dcea037f57bda425dd209f3ec643da2f0b74227f68d09dab0b3bb36
FROM ${BASE_IMAGE} AS base

RUN apt-get update && apt-get install -y --no-install-recommends \
    git libegl1 libgl1 libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/src/2027-challenge \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_LINK_MODE=hardlink \
    XDG_CACHE_HOME=/tmp/air-hockey-cache \
    MUJOCO_GL=egl \
    PATH="/opt/venv/bin:$PATH"

FROM base AS eval
WORKDIR /src
COPY pyproject.toml uv.lock /src/2027-challenge/
# Cache locked dependencies independently of Agent and documentation changes.
RUN cd /src/2027-challenge && uv sync --locked --no-dev --no-cache \
    --extra classic --extra tournament --no-install-project
COPY README.md LICENSE NOTICE run.py /src/2027-challenge/
COPY air_hockey_agent /src/2027-challenge/air_hockey_agent/
COPY air_hockey_challenge /src/2027-challenge/air_hockey_challenge/
COPY air_hockey_mjlab /src/2027-challenge/air_hockey_mjlab/
COPY baseline /src/2027-challenge/baseline/
COPY examples /src/2027-challenge/examples/
# The venv and its dependencies are wholly inside the image. The temporary
# download cache is removed; hardlinks avoid duplicating CUDA wheels on disk.
RUN cd /src/2027-challenge && uv sync --locked --no-dev --no-cache \
    --extra classic --extra tournament --no-editable

ENV XDG_CONFIG_HOME=/tmp/air-hockey-config
CMD ["python", "2027-challenge/run.py", "-e", "tournament"]

FROM eval AS dev
WORKDIR /src/2027-challenge
CMD ["bash"]
