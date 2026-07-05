#!/usr/bin/env bash
# Server deployment: pull the latest code and rebuild the container.
#
# One-time server setup:
#   git clone <repo-url> ocrai && cd ocrai
#   cp .env.docker .env.docker   # already committed; edit if needed
#   mkdir -p models/weights && cp /path/to/meter_yolo.pt models/weights/
#
# Then to deploy (or re-deploy) run:  ./deploy.sh
set -euo pipefail

cd "$(dirname "$0")"

echo "==> Pulling latest code"
git pull --ff-only

echo "==> Building and starting containers"
docker compose up -d --build

echo "==> Pruning old images"
docker image prune -f

echo "==> Waiting for health"
for i in $(seq 1 20); do
  status=$(curl -fsS http://localhost:8000/api/v1/vision/health 2>/dev/null || true)
  if [ -n "$status" ]; then
    echo "Service is up: $status"
    exit 0
  fi
  sleep 3
done

echo "Service did not become healthy in time. Check: docker compose logs" >&2
exit 1
