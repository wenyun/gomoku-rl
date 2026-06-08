#!/usr/bin/env bash
# Runs INSIDE the container. The container is given only the last 4 physical
# GPUs (4,5,6,7), which CUDA renumbers to 0,1,2,3 inside. We split them as:
#   * AlphaZero (the main event) self-play across GPUs 0,1,2, trainer on GPU 0
#   * REINFORCE and DQN share GPU 3 (lightweight baselines)
#
# Self-healing: AlphaZero runs in the foreground here. If it fails to start
# repeatedly in quick succession (the tell-tale of the Docker/NVIDIA cgroup bug
# where a running container loses GPU access for NEW processes -- in-container
# retries cannot fix that), the supervisor EXITS non-zero so Docker's
# `--restart on-failure` recreates the container, which restores GPU access.
# AlphaZero then resumes from its last checkpoint. A clean deadline exit is 0,
# so it does not loop forever.
set -uo pipefail

BUDGET_HOURS="${BUDGET_HOURS:-11}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
mkdir -p /workspace/logs /workspace/runs /workspace/.cache_home

# Persisted deadline: compute once, reuse across container restarts.
DEADLINE_FILE="/workspace/runs/.overnight_deadline"
if [ -f "$DEADLINE_FILE" ]; then
  DEADLINE="$(cat "$DEADLINE_FILE")"
else
  DEADLINE=$(( $(date +%s) + BUDGET_HOURS * 3600 ))
  echo "$DEADLINE" > "$DEADLINE_FILE"
fi
NOW=$(date +%s)
REMAIN=$(( DEADLINE - NOW ))
if [ "$REMAIN" -le 0 ]; then
  echo "[supervisor] deadline already passed; nothing to do."
  exit 0
fi
echo "[supervisor] start $(date); ${REMAIN}s left until deadline $(date -d @${DEADLINE} 2>/dev/null || echo ${DEADLINE})"

# Retry loop for the (backgrounded) baselines: restart until the deadline.
run_with_retry() {
  local name="$1"; shift
  local log="/workspace/logs/${name}.log"
  while [ "$(date +%s)" -lt "$DEADLINE" ]; do
    echo "[supervisor] ($name) starting $(date)" | tee -a "$log"
    "$@" >> "$log" 2>&1
    local rc=$?
    local remaining=$(( DEADLINE - $(date +%s) ))
    if [ "$remaining" -le 30 ]; then
      echo "[supervisor] ($name) deadline reached (rc=$rc)" | tee -a "$log"
      break
    fi
    echo "[supervisor] ($name) exited rc=$rc with ${remaining}s left; restarting in 15s" | tee -a "$log"
    sleep 15
  done
}

# ----- REINFORCE and DQN: lightweight baselines sharing GPU 3 (backgrounded) -----
run_with_retry reinforce \
  timeout "${REMAIN}s" python -m gomoku.reinforce.train \
    --board-size 15 --channels 64 --blocks 5 \
    --games-per-iter 64 --iters 1000000 --temperature 1.0 \
    --eval-every 100 --eval-games 30 --save-every 50 \
    --device cuda:3 --out runs/reinforce15 &

run_with_retry dqn \
  timeout "${REMAIN}s" python -m gomoku.dqn.train \
    --board-size 15 --channels 64 --blocks 5 \
    --steps 50000000 --capacity 400000 --batch-size 512 \
    --eval-every 20000 --eval-games 30 \
    --device cuda:3 --out runs/dqn15 &

# ----- AlphaZero: foreground, with container-recreate-on-repeated-failure -----
AZ_LOG="/workspace/logs/alphazero.log"
fast_fails=0
while [ "$(date +%s)" -lt "$DEADLINE" ]; do
  REMAIN_HOURS=$(awk "BEGIN{printf \"%.3f\", ($DEADLINE - $(date +%s))/3600}")
  echo "[supervisor] (alphazero) starting $(date); ${REMAIN_HOURS}h left" | tee -a "$AZ_LOG"
  t0=$(date +%s)
  python -m gomoku.alphazero.orchestrate \
    --board-size 15 --n-in-row 5 --channels 128 --blocks 10 \
    --selfplay-gpus 0,1,2 --trainer-gpu 0 \
    --workers 15 --games-in-parallel 8 --simulations 256 --move-radius 2 --c-puct 2.0 \
    --temperature-moves 16 --batch-size 2048 --capacity 1000000 \
    --min-buffer 8000 --samples-per-step 128 --sync-every 100 --ckpt-every 1000 \
    --eval-every 2500 --eval-sims 100 --eval-games 14 \
    --hours "${REMAIN_HOURS}" --resume --out runs/az15 >> "$AZ_LOG" 2>&1
  rc=$?
  dur=$(( $(date +%s) - t0 ))
  remaining=$(( DEADLINE - $(date +%s) ))
  if [ "$remaining" -le 30 ]; then
    echo "[supervisor] (alphazero) deadline reached (rc=$rc)" | tee -a "$AZ_LOG"
    break
  fi
  if [ "$dur" -lt 120 ]; then fast_fails=$((fast_fails + 1)); else fast_fails=0; fi
  echo "[supervisor] (alphazero) exited rc=$rc dur=${dur}s fast_fails=${fast_fails}; ${remaining}s left" | tee -a "$AZ_LOG"
  if [ "$fast_fails" -ge 4 ]; then
    echo "[supervisor] AlphaZero keeps failing fast (container likely lost GPU access). Exiting so Docker recreates the container with fresh GPUs." | tee -a "$AZ_LOG"
    exit 1
  fi
  sleep 15
done

echo "[supervisor] all jobs done $(date)"
