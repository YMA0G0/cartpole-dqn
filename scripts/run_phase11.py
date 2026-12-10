"""Phase 11 controlled DQN experiments: step-budget runner (isolated).

Reuses DQNAgent/ReplayBuffer/evaluate_agent primitives with the same
per-step order as trainer.py (select -> step -> push -> update -> target
sync), but budgets training in ENVIRONMENT STEPS (training.max_env_steps)
with evaluation at fixed step intervals (training.eval_every_steps),
instead of the legacy episode-count loop. The legacy trainer path is
untouched. Epsilon uses the Phase 10C episode-based schedule unchanged
(agent.compute_epsilon with epsilon_decay_mode from config; see
PHASE_11_REPORT.md deviation note).

Arms differ ONLY by their declared intervention in agent config:
  B0 baseline: initialization=default, double_dqn=False, tau=None
  B1 orthogonal: initialization=orthogonal
  B2 double DQN: double_dqn=True
  B3 soft target: tau=0.005 (Polyak every step; no hard sync)

Usage:
  python scripts/run_phase11.py --config <yaml>            # single run
  python scripts/run_phase11.py --run-all <config_dir> --workers 8
Outputs per run under its directory: config_used.yaml, train_summary.json,
eval_records.jsonl, checkpoints/{best,final}.pt (+ .meta.json sidecars).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from cartpole_dqn.agent import DQNAgent, DQNConfig
from cartpole_dqn.checkpoint import save_checkpoint
from cartpole_dqn.environment import make_env, reset_env, step_env
from cartpole_dqn.evaluation import evaluate_agent
from cartpole_dqn.replay_buffer import ReplayBuffer
from cartpole_dqn.utils import ensure_dir, load_yaml, save_json, save_yaml, set_global_seed

# Fixed deterministic evaluation seeds (paired across arms/seeds/checkpoints).
EVAL_SEEDS = list(range(100000, 100100))
ARMS = ("B0", "B1", "B2", "B3")


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    h.update(p.read_bytes())
    return h.hexdigest()


def source_hashes() -> dict[str, str]:
    root = Path(__file__).resolve().parents[1]
    files = {
        "src/cartpole_dqn/agent.py": root / "src/cartpole_dqn/agent.py",
        "src/cartpole_dqn/network.py": root / "src/cartpole_dqn/network.py",
        "src/cartpole_dqn/trainer.py": root / "src/cartpole_dqn/trainer.py",
        "src/cartpole_dqn/replay_buffer.py": root / "src/cartpole_dqn/replay_buffer.py",
        "src/cartpole_dqn/evaluation.py": root / "src/cartpole_dqn/evaluation.py",
        "scripts/run_phase11.py": Path(__file__).resolve(),
    }
    return {k: _sha256_file(p) for k, p in files.items()}


def config_hash(cfg: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()


def build_agent(cfg: dict[str, Any]) -> tuple[DQNAgent, ReplayBuffer, int]:
    project, agent_cfg = cfg.get("project", {}), cfg.get("agent", {})
    buf_cfg, exp_cfg = cfg.get("replay_buffer", {}), cfg.get("exploration", {})
    seed = int(project.get("seed", 42))
    set_global_seed(seed)
    torch.set_num_threads(1)
    dqn_config = DQNConfig(
        gamma=float(agent_cfg.get("gamma", 0.99)),
        learning_rate=float(agent_cfg.get("learning_rate", 1e-3)),
        batch_size=int(agent_cfg.get("batch_size", 64)),
        target_update_steps=int(agent_cfg.get("target_update_steps", 500)),
        tau=agent_cfg.get("tau", None),
        max_grad_norm=float(agent_cfg.get("max_grad_norm", 10.0)),
        epsilon_start=float(exp_cfg.get("epsilon_start", 1.0)),
        epsilon_end=float(exp_cfg.get("epsilon_end", 0.05)),
        epsilon_decay_steps=int(exp_cfg.get("epsilon_decay_steps", 200)),
        epsilon_decay_mode=str(exp_cfg.get("epsilon_decay_mode", "episode")),
        initialization=str(agent_cfg.get("initialization", "default")),
        double_dqn=bool(agent_cfg.get("double_dqn", False)),
    )
    env = make_env(str(cfg.get("environment", {}).get("env_id", "CartPole-v1")), seed=seed)
    state_dim = int(env.observation_space.shape[0])  # type: ignore[attr-defined]
    action_dim = int(env.action_space.n)  # type: ignore[attr-defined]
    hidden_dims = tuple(int(x) for x in agent_cfg.get("hidden_dims", [128, 128]))
    agent = DQNAgent(
        state_dim=state_dim, action_dim=action_dim, hidden_dims=hidden_dims,
        config=dqn_config, device="cpu", seed=seed,
    )
    buffer = ReplayBuffer(int(buf_cfg.get("capacity", 10000)), seed=seed)
    return agent, buffer, seed


def run_one(cfg: dict[str, Any], out_dir: str | Path) -> dict[str, Any]:
    """Run one Phase 11 (arm, seed) training run; write all artifacts to out_dir."""
    t0 = time.time()
    out = Path(out_dir)
    ensure_dir(out / "checkpoints")
    train_cfg = cfg.get("training", {})
    max_env_steps = int(train_cfg.get("max_env_steps", 100000))
    eval_every_steps = int(train_cfg.get("eval_every_steps", 10000))
    eval_episodes = int(train_cfg.get("eval_episodes", 100))
    max_steps_per_episode = int(train_cfg.get("max_steps_per_episode", 500))
    min_buffer_size = int(cfg.get("replay_buffer", {}).get("min_size", 1000))
    env_id = str(cfg.get("environment", {}).get("env_id", "CartPole-v1"))
    eval_seeds = EVAL_SEEDS[:eval_episodes]
    phase11 = cfg.get("phase11", {})

    agent, buffer, seed = build_agent(cfg)
    env = make_env(env_id, seed=seed)

    history: dict[str, list[Any]] = {k: [] for k in (
        "episode", "episode_reward", "episode_length", "epsilon", "mean_loss",
        "mean_q_value", "mean_target_q_value", "mean_td_error_abs",
        "mean_grad_norm_before_clip", "grad_clipped_fraction", "global_step",
        "budget_interrupted")}
    eval_curve: list[dict[str, Any]] = []
    eval_record_rows: list[dict[str, Any]] = []
    best_mean, best_info = -float("inf"), {}

    global_step = 0
    episode = 0
    while global_step < max_env_steps:
        episode += 1
        state, _ = reset_env(env, seed=seed + episode)
        epsilon = agent.compute_epsilon(episode=episode, env_step=global_step)
        losses: list[float] = []
        q_means: list[float] = []
        target_means: list[float] = []
        losses_td: list[float] = []
        grads: list[float] = []
        clipped = 0
        updates = 0
        total_reward = 0.0
        steps = 0
        done = False
        budget_interrupted = False
        while not done and steps < max_steps_per_episode:
            action = agent.select_action(state, epsilon=epsilon)
            next_state, reward, terminated, truncated, _ = step_env(env, action)
            buffer.push(state, action, reward, next_state, terminated, truncated)
            state = next_state
            total_reward += reward
            steps += 1
            global_step += 1
            agent.total_env_steps = global_step

            if len(buffer) >= min_buffer_size:
                m = agent.update(buffer)
                updates += 1
                losses.append(float(m["loss"]))
                q_means.append(float(m["q_mean"]))
                target_means.append(float(m["target_mean"]))
                losses_td.append(float(m["td_error_abs_mean"]))
                grads.append(float(m["grad_norm_before_clip"]))
                clipped += int(bool(m["grad_clipped"]))
                agent.maybe_update_target(env_step=global_step)

            if global_step % eval_every_steps == 0:
                res = evaluate_agent(
                    agent, env_id=env_id, episodes=eval_episodes, seeds=eval_seeds,
                    epsilon=0.0, max_steps_per_episode=max_steps_per_episode)
                rewards = np.asarray(res.episode_rewards, dtype=np.float64)
                entry = {
                    "global_step": int(global_step), "episode": int(episode),
                    "mean_reward": float(res.mean_reward), "std_reward": float(res.std_reward),
                    "median_reward": float(np.median(rewards)),
                    "min_reward": float(rewards.min()), "max_reward": float(rewards.max()),
                    "success_rate_ge_475": float(np.mean(rewards >= 475)),
                    "success_threshold": 475, "n_episodes": int(eval_episodes),
                    "eval_seeds": [int(s) for s in eval_seeds]}
                eval_curve.append(entry)
                for i, (r_, l_, s_) in enumerate(zip(
                        res.episode_rewards, res.episode_lengths, res.episode_seeds, strict=True)):
                    eval_record_rows.append({
                        "global_step": int(global_step), "training_episode": int(episode),
                        "eval_index": i, "seed": int(s_), "reward": float(r_), "length": int(l_)})
                if res.mean_reward > best_mean:
                    best_mean = float(res.mean_reward)
                    best_info = dict(entry)
                    save_checkpoint(
                        out / "checkpoints" / "best.pt", agent=agent, replay_buffer=buffer,
                        episode=episode, global_step=global_step, epsilon=epsilon, config=cfg,
                        training_history={"eval_curve": eval_curve},
                        extra={"best_eval_mean_reward": best_mean, "arm": phase11.get("arm"),
                               "seed": seed, "selection": "validation eval mean (100 greedy eps)"})

            if global_step >= max_env_steps:
                budget_interrupted = True
                break
            done = bool(terminated or truncated)

        history["episode"].append(episode)
        history["episode_reward"].append(float(total_reward))
        history["episode_length"].append(int(steps))
        history["epsilon"].append(float(epsilon))
        history["mean_loss"].append(float(np.mean(losses)) if losses else float("nan"))
        history["mean_q_value"].append(float(np.mean(q_means)) if q_means else float("nan"))
        history["mean_target_q_value"].append(float(np.mean(target_means)) if target_means else float("nan"))
        history["mean_td_error_abs"].append(float(np.mean(losses_td)) if losses_td else float("nan"))
        history["mean_grad_norm_before_clip"].append(float(np.mean(grads)) if grads else float("nan"))
        history["grad_clipped_fraction"].append(clipped / updates if updates else float("nan"))
        history["global_step"].append(int(global_step))
        history["budget_interrupted"].append(bool(budget_interrupted))

    env.close()
    final_entry = eval_curve[-1] if eval_curve else {}
    save_checkpoint(
        out / "checkpoints" / "final.pt", agent=agent, replay_buffer=buffer,
        episode=episode, global_step=global_step,
        epsilon=agent.compute_epsilon(episode=episode, env_step=global_step), config=cfg,
        training_history={"eval_curve": eval_curve},
        extra={"arm": phase11.get("arm"), "seed": seed})
    save_yaml(cfg, out / "config_used.yaml")
    with (out / "eval_records.jsonl").open("w", encoding="utf-8") as f:
        for row in eval_record_rows:
            f.write(json.dumps(row) + "\n")

    summary = {
        "arm": phase11.get("arm"), "seed": seed,
        "config": cfg, "config_sha256": config_hash(cfg), "source_sha256": source_hashes(),
        "total_env_steps": int(global_step), "total_updates": int(agent.total_updates),
        "num_episodes": int(episode), "wall_seconds": float(time.time() - t0),
        "best_eval": best_info, "final_eval": final_entry,
        "eval_curve": eval_curve, "history": history,
        "protocol": {"max_env_steps": max_env_steps, "eval_every_steps": eval_every_steps,
                     "eval_episodes": eval_episodes, "eval_seeds": eval_seeds,
                     "success_threshold": 475},
    }
    save_json(summary, out / "train_summary.json")
    print(f"[phase11] arm={summary['arm']} seed={seed} steps={global_step} "
          f"best={best_info.get('mean_reward')} final={final_entry.get('mean_reward')} "
          f"wall={summary['wall_seconds']:.1f}s -> {out}", flush=True)
    return summary


def _run_from_path(config_path: str) -> dict[str, Any]:
    cfg = load_yaml(config_path)
    meta = cfg.get("phase11", {})
    root = Path(__file__).resolve().parents[1]
    out_dir = root / meta.get("output_dir", f"experiments/raw/phase11/runs/{meta.get('arm')}_seed{meta.get('seed')}")
    return run_one(cfg, out_dir)


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 11 step-budget DQN runner")
    ap.add_argument("--config", type=Path, default=None, help="single run config YAML")
    ap.add_argument("--run-all", type=Path, default=None, help="directory of config YAMLs")
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()
    if args.run_all:
        paths = sorted(str(p) for p in args.run_all.glob("config_*.yaml"))
        if not paths:
            raise SystemExit(f"no config_*.yaml in {args.run_all}")
        if args.workers > 1:
            with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
                futs = {ex.submit(_run_from_path, p): p for p in paths}
                for fut in concurrent.futures.as_completed(futs):
                    fut.result()  # propagate failures loudly
        else:
            for p in paths:
                _run_from_path(p)
    elif args.config:
        _run_from_path(str(args.config))
    else:
        ap.error("pass --config or --run-all")


if __name__ == "__main__":
    main()
