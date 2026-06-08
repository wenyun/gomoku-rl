#!/usr/bin/env bash
# Launch the overnight training in a detached Docker container. By default it
# uses only the last 4 physical GPUs (4,5,6,7); override with GOMOKU_GPUS.
# Output (checkpoints, TensorBoard logs) lands in ./runs and ./logs, owned by
# the host user. Safe to re-run: it replaces any previous overnight container.
#
#   scripts/run_overnight.sh            # start
#   docker logs -f gomoku_overnight     # follow the supervisor
#   tail -f logs/alphazero.log          # follow AlphaZero specifically
#   docker stop gomoku_overnight        # stop everything
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NAME="gomoku_overnight"
BUDGET_HOURS="${BUDGET_HOURS:-11}"
# Only expose the last 4 physical GPUs (4,5,6,7) to the container. Inside the
# container CUDA renumbers them to 0,1,2,3, which is what the supervisor uses.
# Override with GOMOKU_GPUS (e.g. '"device=0,1,2,3,4,5,6,7"') if ever needed.
GPU_FLAG="${GOMOKU_GPUS:-\"device=4,5,6,7\"}"

mkdir -p "${REPO_DIR}/logs" "${REPO_DIR}/runs" "${REPO_DIR}/.cache_home"

docker rm -f "${NAME}" >/dev/null 2>&1 || true

# Fresh deadline for a brand-new launch (the supervisor persists it; remove any
# stale one so a new run gets the full budget).
rm -f "${REPO_DIR}/runs/.overnight_deadline"

# --restart on-failure: if the container is killed externally (this is a shared
# host), Docker restarts it and training resumes from checkpoint. A clean exit
# (budget reached) returns 0, so it will NOT loop forever.
docker run -d --name "${NAME}" \
  --gpus "${GPU_FLAG}" \
  --shm-size=64g \
  --restart on-failure:100 \
  --user "$(id -u):$(id -g)" \
  -e HOME=/workspace/.cache_home \
  -e PYTHONPATH=/workspace \
  -e BUDGET_HOURS="${BUDGET_HOURS}" \
  -v "${REPO_DIR}:/workspace" \
  -w /workspace \
  gomoku-rl:latest \
  bash scripts/overnight_supervisor.sh

echo "Started container '${NAME}' (budget ${BUDGET_HOURS}h)."
echo "Follow with:  docker logs -f ${NAME}"
echo "Per-job logs: logs/alphazero.log  logs/reinforce.log  logs/dqn.log"
