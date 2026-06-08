"""Multi-GPU AlphaZero training driver, built to run unattended overnight.

Architecture (the classic AlphaZero actor/learner split)
--------------------------------------------------------

    +-------------------+        samples (state, pi, z)        +-----------+
    |  self-play worker | -----------------------------------> |           |
    |  (GPU g, MCTS)    |                                       |  trainer  |
    +-------------------+                                       | (learner) |
            ...  many workers, spread across GPUs ...           |           |
    +-------------------+   <----------------------------------  |           |
    |  self-play worker |     reload weights from weights.pt    +-----------+
    +-------------------+

* **Self-play workers** each hold a copy of the network on their assigned GPU,
  play batches of games with MCTS, and push the resulting samples onto a shared
  queue. They periodically reload the newest weights from a file the trainer
  writes (atomic rename, so a half-written file is never read).
* **The trainer** drains the queue into a replay window, runs gradient steps,
  writes fresh weights for the workers, evaluates against the heuristic
  baseline, and checkpoints for crash recovery.

Why this design: MCTS self-play is CPU-heavy and embarrassingly parallel, so we
run many worker processes (we have 256 CPU cores) while a single learner keeps
the network improving. Workers and learner are decoupled, so a worker crash
just means a brief dip in data, not a dead run -- the trainer restarts it.

Run:
    python -m gomoku.alphazero.orchestrate --out runs/az15 \
        --trainer-gpu 0 --selfplay-gpus 0,1,2,3,4,5 --workers 24
"""

from __future__ import annotations

import argparse
import os
import signal
import time
from typing import List

import numpy as np
import torch
import torch.multiprocessing as mp

from gomoku.alphazero.mcts import MCTSConfig
from gomoku.alphazero.model import PolicyValueNet
from gomoku.alphazero.replay import ReplayWindow
from gomoku.alphazero.selfplay import SelfPlayConfig, generate_selfplay
from gomoku.alphazero.train import build_model, compute_loss, evaluate
from gomoku.encoding import NUM_CHANNELS


# --------------------------------------------------------------------- weights
def atomic_save_weights(net, path: str) -> None:
    """Write CPU weights to ``path`` atomically (workers may read concurrently)."""
    tmp = path + ".tmp"
    state = {k: v.detach().cpu() for k, v in net.state_dict().items()}
    torch.save(state, tmp)
    os.replace(tmp, path)


def load_weights_into(net, path: str, device) -> None:
    state = torch.load(path, map_location=device)
    net.load_state_dict(state)


# ----------------------------------------------------------------- self-play
def selfplay_worker(worker_id, gpu_id, weights_path, sample_queue, stop_event, cfg):
    """Continuously generate self-play data on one GPU until told to stop."""
    try:
        # Pin to exactly one GPU *before* any CUDA call. This avoids the
        # "No CUDA GPUs are available" failures we saw when dozens of workers
        # initialised CUDA contexts on the same visible device set at once;
        # each worker now sees a single device as cuda:0.
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        torch.set_num_threads(1)
        time.sleep(0.25 * worker_id)  # stagger startup to avoid an init storm
        device = "cuda:0"

        net = None
        for attempt in range(20):
            try:
                if not torch.cuda.is_available():
                    raise RuntimeError("cuda not yet available")
                net = build_model(cfg["board_size"], cfg["channels"], cfg["blocks"]).to(device)
                break
            except Exception as e:
                print(f"[worker {worker_id}] cuda init retry {attempt}: {e}", flush=True)
                time.sleep(2.0)
        if net is None:
            print(f"[worker {worker_id}] giving up on cuda init", flush=True)
            return
        net.eval()
        rng = np.random.default_rng(cfg["seed"] + 1000 + worker_id)

        sp = SelfPlayConfig(
            board_size=cfg["board_size"],
            n_in_row=cfg["n_in_row"],
            games_in_parallel=cfg["games_in_parallel"],
            temperature_moves=cfg["temperature_moves"],
        )
        mcts = MCTSConfig(num_simulations=cfg["simulations"], c_puct=cfg["c_puct"],
                          move_radius=cfg["move_radius"])

        last_mtime = 0.0
        # Wait for the first weights file the trainer writes.
        while not stop_event.is_set() and not os.path.exists(weights_path):
            time.sleep(0.5)

        while not stop_event.is_set():
            try:
                mtime = os.path.getmtime(weights_path)
                if mtime != last_mtime:
                    load_weights_into(net, weights_path, device)
                    last_mtime = mtime
            except (FileNotFoundError, RuntimeError):
                time.sleep(0.2)
                continue

            samples = generate_selfplay(net, device, sp, mcts, rng)
            # Send as numpy arrays in one chunk (cheaper than per-sample puts).
            states = np.stack([s for s, _, _ in samples])
            pis = np.stack([p for _, p, _ in samples])
            zs = np.array([z for _, _, z in samples], dtype=np.float32)
            try:
                sample_queue.put((states, pis, zs), timeout=30)
            except Exception:
                pass  # queue full / shutting down -> drop this batch, keep going
    except Exception as e:  # pragma: no cover - keep the run alive on worker error
        print(f"[worker {worker_id}] crashed: {e}", flush=True)


# -------------------------------------------------------------------- trainer
def main():
    ap = argparse.ArgumentParser(description="Overnight multi-GPU AlphaZero")
    ap.add_argument("--board-size", type=int, default=15)
    ap.add_argument("--n-in-row", type=int, default=5)
    ap.add_argument("--channels", type=int, default=128)
    ap.add_argument("--blocks", type=int, default=10)
    # self-play
    ap.add_argument("--selfplay-gpus", type=str, default="0,1,2,3,4,5")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--games-in-parallel", type=int, default=32)
    ap.add_argument("--simulations", type=int, default=256)
    ap.add_argument("--c-puct", type=float, default=2.0)
    ap.add_argument("--move-radius", type=int, default=2)
    ap.add_argument("--temperature-moves", type=int, default=16)
    ap.add_argument("--queue-size", type=int, default=64)
    # trainer
    ap.add_argument("--trainer-gpu", type=int, default=0)
    ap.add_argument("--capacity", type=int, default=1_000_000)
    ap.add_argument("--batch-size", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--min-buffer", type=int, default=20000)
    ap.add_argument("--samples-per-step", type=float, default=0.0,
                    help="throttle the learner to at most 1 grad step per this many NEW "
                         "self-play samples (0 = no throttle). Caps replay reuse so the "
                         "learner cannot overfit stale data faster than self-play renews it.")
    ap.add_argument("--sync-every", type=int, default=200, help="grad steps between weight pushes")
    ap.add_argument("--ckpt-every", type=int, default=1000)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--eval-sims", type=int, default=120)
    ap.add_argument("--eval-games", type=int, default=30)
    ap.add_argument("--max-steps", type=int, default=2_000_000)
    ap.add_argument("--hours", type=float, default=0.0, help="wall-clock budget; 0 = unlimited")
    ap.add_argument("--out", type=str, default="runs/az15")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from torch.utils.tensorboard import SummaryWriter

    os.makedirs(args.out, exist_ok=True)
    ckpt_dir = os.path.join(args.out, "ckpt")
    os.makedirs(ckpt_dir, exist_ok=True)
    weights_path = os.path.join(args.out, "weights.pt")
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    train_device = f"cuda:{args.trainer_gpu}"
    # Retry CUDA init: transient "Can't initialize NVML" / device-busy hiccups can
    # occur right after another container releases the GPUs on this shared host.
    net = None
    for attempt in range(30):
        try:
            torch.cuda.set_device(args.trainer_gpu)
            net = build_model(args.board_size, args.channels, args.blocks).to(train_device)
            break
        except Exception as e:
            print(f"[trainer] cuda init retry {attempt}: {e}", flush=True)
            time.sleep(3.0)
    if net is None:
        raise RuntimeError("trainer could not initialise CUDA after retries")
    opt = torch.optim.Adam(net.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    step = 0
    best_heur = -1.0
    resume_path = os.path.join(ckpt_dir, "trainer.pt")
    if args.resume and os.path.exists(resume_path):
        ckpt = torch.load(resume_path, map_location=train_device)
        net.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["opt"])
        step = ckpt.get("step", 0)
        best_heur = ckpt.get("best_heur", -1.0)
        print(f"[trainer] resumed from step {step}", flush=True)
    # Baseline for the self-play throttle: `samples_seen` is session-local (starts
    # at 0 every launch), so the gate must compare against steps taken THIS session,
    # not the restored absolute `step` -- otherwise after a resume the gate blocks
    # all training until ~step*samples_per_step samples accumulate (hours).
    start_step = step

    window = ReplayWindow(args.capacity, NUM_CHANNELS, args.board_size)
    writer = SummaryWriter(args.out)

    # Publish initial weights so workers can start immediately.
    atomic_save_weights(net, weights_path)

    cfg = dict(
        board_size=args.board_size, n_in_row=args.n_in_row, channels=args.channels,
        blocks=args.blocks, games_in_parallel=args.games_in_parallel,
        temperature_moves=args.temperature_moves, simulations=args.simulations,
        c_puct=args.c_puct, move_radius=args.move_radius, seed=args.seed,
    )
    gpus = [int(g) for g in args.selfplay_gpus.split(",") if g != ""]
    sample_queue: mp.Queue = mp.Queue(maxsize=args.queue_size)
    stop_event = mp.Event()

    def spawn_worker(wid):
        gpu = gpus[wid % len(gpus)]
        p = mp.Process(target=selfplay_worker,
                       args=(wid, gpu, weights_path, sample_queue, stop_event, cfg),
                       daemon=True)
        p.start()
        return p

    workers = [spawn_worker(w) for w in range(args.workers)]
    print(f"[trainer] {len(workers)} self-play workers on GPUs {gpus}; "
          f"training on {train_device}; logging to {args.out}", flush=True)

    def shutdown(*_):
        print("[trainer] shutting down...", flush=True)
        stop_event.set()
    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    start = time.time()
    last_log = start
    samples_seen = 0
    last_loss = (0.0, 0.0, 0.0)

    try:
        while not stop_event.is_set() and step < args.max_steps:
            if args.hours > 0 and (time.time() - start) > args.hours * 3600:
                print("[trainer] wall-clock budget reached", flush=True)
                break

            # Drain a handful of sample chunks from the queue (backpressure on workers).
            for _ in range(16):
                try:
                    states, pis, zs = sample_queue.get_nowait()
                except Exception:
                    break
                window.add_arrays(states, pis, zs)
                samples_seen += len(zs)

            if len(window) < args.min_buffer:
                time.sleep(0.2)
                continue

            # Throttle: keep the train-steps : fresh-samples ratio bounded so the
            # learner cannot race ahead of self-play and overfit a stale window.
            if args.samples_per_step > 0 and (step - start_step) >= samples_seen / args.samples_per_step:
                time.sleep(0.05)
                continue

            # One gradient step.
            net.train()
            s, p, z = window.sample_batch(args.batch_size, rng, augment=True)
            s = torch.from_numpy(s).to(train_device, non_blocking=True)
            p = torch.from_numpy(p).to(train_device, non_blocking=True)
            z = torch.from_numpy(z).to(train_device, non_blocking=True)
            loss, vloss, ploss = compute_loss(net, s, p, z)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            step += 1
            last_loss = (float(loss), float(vloss), float(ploss))

            if step % args.sync_every == 0:
                atomic_save_weights(net, weights_path)

            if time.time() - last_log > 30:
                rate = samples_seen / max(1e-6, time.time() - start)
                writer.add_scalar("loss/total", last_loss[0], step)
                writer.add_scalar("loss/value", last_loss[1], step)
                writer.add_scalar("loss/policy", last_loss[2], step)
                writer.add_scalar("data/window", len(window), step)
                writer.add_scalar("data/samples_seen", samples_seen, step)
                writer.add_scalar("data/samples_per_sec", rate, step)
                writer.add_scalar("data/queue", sample_queue.qsize(), step)
                print(f"[trainer] step={step} loss={last_loss[0]:.3f} "
                      f"v={last_loss[1]:.3f} p={last_loss[2]:.3f} window={len(window)} "
                      f"samples/s={rate:.0f} q={sample_queue.qsize()}", flush=True)
                last_log = time.time()
                # Restart any dead workers.
                for wid, wp in enumerate(workers):
                    if not wp.is_alive():
                        print(f"[trainer] restarting dead worker {wid}", flush=True)
                        workers[wid] = spawn_worker(wid)

            if step % args.ckpt_every == 0:
                torch.save({"model": net.state_dict(), "opt": opt.state_dict(),
                            "step": step, "best_heur": best_heur, "args": vars(args)},
                           resume_path)
                torch.save({"model": net.state_dict(), "args": vars(args), "step": step},
                           os.path.join(args.out, "latest.pt"))

            if step % args.eval_every == 0:
                wr_rand, wr_heur = evaluate(net, train_device, args.board_size,
                                            args.n_in_row, args.eval_sims, args.eval_games)
                writer.add_scalar("eval/winrate_vs_random", wr_rand, step)
                writer.add_scalar("eval/winrate_vs_heuristic", wr_heur, step)
                print(f"[trainer] EVAL step={step} vs_random={wr_rand:.2f} "
                      f"vs_heuristic={wr_heur:.2f} best={best_heur:.2f}", flush=True)
                if wr_heur >= best_heur:
                    best_heur = wr_heur
                    torch.save({"model": net.state_dict(), "args": vars(args),
                                "step": step, "winrate_vs_heuristic": wr_heur},
                               os.path.join(args.out, "best.pt"))
    finally:
        stop_event.set()
        atomic_save_weights(net, weights_path)
        torch.save({"model": net.state_dict(), "opt": opt.state_dict(),
                    "step": step, "best_heur": best_heur, "args": vars(args)}, resume_path)
        writer.close()
        time.sleep(1)
        for wp in workers:
            if wp.is_alive():
                wp.terminate()
        print(f"[trainer] stopped at step {step}", flush=True)


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
