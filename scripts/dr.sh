#!/usr/bin/env bash
# "docker run" helper: run a command inside the gomoku-rl container with the
# repo bind-mounted and all GPUs available.
#
# Usage:
#   scripts/dr.sh python -m pytest -q
#   scripts/dr.sh python -m gomoku.cli play --black heuristic --white random
#
# Set GOMOKU_GPUS to restrict GPUs, e.g. GOMOKU_GPUS='"device=0,1"' scripts/dr.sh ...
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
GPUS="${GOMOKU_GPUS:-all}"

exec docker run --rm -it \
  --gpus "${GPUS}" \
  --shm-size=32g \
  -v "${REPO_DIR}:/workspace" \
  -w /workspace \
  -e PYTHONPATH=/workspace \
  gomoku-rl:latest "$@"
