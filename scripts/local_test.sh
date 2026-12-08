#!/usr/bin/env bash
# Build the eval image and play a local tournament inside it; arguments are forwarded to run.py.
set -euo pipefail
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PROJECT_DIR=$(dirname -- "$SCRIPT_DIR")
AIR_HOCKEY_IMAGE=${AIR_HOCKEY_IMAGE:-air-hockey-mjlab:local}
AIR_HOCKEY_LOG_DIR=${AIR_HOCKEY_LOG_DIR:-"$PROJECT_DIR/logs/docker-local-$(date +%Y-%m-%d_%H-%M-%S)-$$"}
mkdir -p -- "$AIR_HOCKEY_LOG_DIR"
AIR_HOCKEY_LOG_DIR=$(cd -- "$AIR_HOCKEY_LOG_DIR" && pwd)

docker build --target eval -t "$AIR_HOCKEY_IMAGE" "$PROJECT_DIR"
docker run --rm --user "$(id -u):$(id -g)" \
    --mount "type=bind,src=$AIR_HOCKEY_LOG_DIR,dst=/results" \
    "$AIR_HOCKEY_IMAGE" python 2027-challenge/run.py -e tournament \
    --log_dir /results "$@"
