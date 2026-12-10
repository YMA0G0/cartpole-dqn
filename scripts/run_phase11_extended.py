"""Phase 11 Track B (extended training budget) — isolated runner.

Separate experiment family: experiments/raw/phase11_extended/. Track A sources
and artifacts are untouched. Reuses DQNAgent/ReplayBuffer/evaluate_agent
primitives with the same per-step order as trainer.py
(select -> step -> push -> update -> target sync).

Single controlled change set vs Phase 10C baseline + budget/observation:
  - training budget: 100,000 env steps/run (Phase 10C: ~28k steps/400 eps)
  - evaluation at fixed step intervals x 100 greedy episodes, recorded seeds
  - epsilon schedule REPLACES Phase 10C's episode-based decay with:
      epsilon(step): 1.0 -> 0.1 linearly over steps [0, 20000], 0.1 after;
      value used for action at global step t is linear_epsilon(t).
  - NO other learning change: initialization=default, double_dqn=False, tau=None
  - hard target sync every 500 steps; lr/batch/gamma/clip/replay unchanged.

Usage:
  python scripts/run_phase11_extended.py --config <yaml>
  python scripts/run_phase11_extended.py --run-all <config_dir> --workers N
  (Nothing launches unless invoked; smoke tests use run_one on tmp dirs.)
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

EVAL_SEEDS = list(range(100000, 100100))

EPSILON_START = 1.0
EPSILON_END = 0.1
EPSILON_DECAY_STEPS = 20000


def linear_epsilon(
    step: int,
    *,
    start: float = EPSILON_START,
    end: float = EPSILON_END,
    decay_steps: int = EPSILON_DECAY_STEPS,
) -> float:
    """Linear step-based epsilon. eps(0)=start, eps(decay_steps)=end, floor at end."""
    if decay_steps <= 0:
        return float(end)
    t = max(0, int(step))
    if t <= 0:
        return float(start)
    if t >= decay_steps:
        return float(end)
    frac = t / float(decay_steps)
    return float(start + (end - start) * frac)


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def source_hashes() -> dict[str, str]:
    root = Path(__file__).resolve().parents[1]
    return {k: _sha256_file(root / k) if not k.startswith("scripts/") else _sha256_file(Path(__file__).resolve())
            for k in ("scripts/run_phase11_extended.py",)} | {
        k: _sha256_file(root / k) for k in (
            "src/cartpole_dqn/agent.py", "src/cartpole_dqn/network.py", "src/cartpole_dqn/trainer.py",
            "src/cartpole_dqn/replay_buffer.py", "src/cartpole_dqn/evaluation.py")}


def config_hash(cfg: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()


def run_one(cfg: dict[str, Any], out_dir: str | Path) -> dict[str, Any]:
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
    phase = cfg.get("phase11_extended", {})
    seed = int(cfg.get("project", {}).get("seed", 42))
    epsilon_start = float(phase.get("epsilon_start", EPSILON_START))
    epsilon_end = float(phase.get("epsilon_end", EPSILON_END))
    epsilon_decay_steps = int(phase.get("epsilon_decay_steps", EPSILON_DECAY_STEPS))

    set_global_seed(seed)
    torch.set_num_threads(1)
    agent_cfg = cfg.get("agent", {})
    assert str(agent_cfg.get("initialization", "default")) == "default"
    assert not bool(agent_cfg.get("double_dqn", False))
    assert agent_cfg.get("tau", None) is None

    dqn_config = DQNConfig(
        gamma=float(agent_cfg.get("gamma", 0.99)),
        learning_rate=float(agent_cfg.get("learning_rate", 1e-3)),
        batch_size=int(agent_cfg.get("batch_size", 64)),
        target_update_steps=int(agent_cfg.get("target_update_steps", 500)),
        tau=None,
        max_grad_norm=float(agent_cfg.get("max_grad_norm", 10.0)),
        initialization="default",
        double_dqn=False,
    )
    hidden_dims = tuple(int(x) for x in agent_cfg.get("hidden_dims", [128, 128]))
    env = make_env(env_id, seed=seed)
    state_dim = int(env.observation_space.shape[0])  # type: ignore[attr-defined]
    action_dim = int(env.action_space.n)  # type: ignore[attr-defined]
    agent = DQNAgent(state_dim=state_dim, action_dim=action_dim, hidden_dims=hidden_dims,
                     config=dqn_config, device="cpu", seed=seed)
    buffer = ReplayBuffer(int(cfg.get("replay_buffer", {}).get("capacity", 10000)), seed=seed)

    history: dict[str, list[Any]] = {k: [] for k in (
        "episode", "episode_reward", "episode_length", "epsilon", "mean_loss", "global_step",
        "mean_q_value", "mean_target_q_value", "mean_td_error_abs", "mean_grad_norm_before_clip",
        "grad_clipped_fraction", "budget_interrupted")}
    eval_curve: list[dict[str, Any]] = []
    eval_record_rows: list[dict[str, Any]] = []
    epsilon_trace: list[tuple[int, float]] = []
    best_mean, best_info = -float("inf"), {}

    global_step = 0
    episode = 0
    while global_step < max_env_steps:
        episode += 1
        state, _ = reset_env(env, seed=seed + episode)
        total_reward = 0.0
        steps = 0
        done = False
        losses: list[float] = []
        q_means: list[float] = []
        target_means: list[float] = []
        td_abs: list[float] = []
        grads: list[float] = []
        clipped = 0
        updates = 0
        budget_interrupted = False
        eps_at_episode_start = linear_epsilon(global_step, start=epsilon_start, end=epsilon_end,
                                              decay_steps=epsilon_decay_steps)
        while not done and steps < max_steps_per_episode:
            epsilon = linear_epsilon(global_step, start=epsilon_start, end=epsilon_end,
                                     decay_steps=epsilon_decay_steps)
            if len(epsilon_trace) == 0 or epsilon_trace[-1][0] != global_step:
                epsilon_trace.append((int(global_step), float(epsilon)))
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
                td_abs.append(float(m["td_error_abs_mean"]))
                grads.append(float(m["grad_norm_before_clip"]))
                clipped += int(bool(m["grad_clipped"]))
                agent.maybe_update_target(env_step=global_step)

            if global_step % eval_every_steps == 0:
                res = evaluate_agent(agent, env_id=env_id, episodes=eval_episodes, seeds=eval_seeds,
                                     epsilon=0.0, max_steps_per_episode=max_steps_per_episode)
                rewards = np.asarray(res.episode_rewards, dtype=np.float64)
                lengths = np.asarray(res.episode_lengths, dtype=np.float64)
                entry = {"global_step": int(global_step), "episode": int(episode),
                         "mean_reward": float(res.mean_reward), "std_reward": float(res.std_reward),
                         "median_reward": float(np.median(rewards)),
                         "success_rate_ge_475": float(np.mean(rewards >= 475)),
                         "success_threshold": 475, "mean_episode_length": float(lengths.mean()),
                         "n_episodes": int(eval_episodes), "eval_seeds": [int(s) for s in eval_seeds],
                         "epsilon_at_checkpoint": float(epsilon)}
                eval_curve.append(entry)
                for i, (r_, l_, s_) in enumerate(zip(res.episode_rewards, res.episode_lengths,
                                                      res.episode_seeds, strict=True)):
                    eval_record_rows.append({"global_step": int(global_step), "training_episode": int(episode),
                                             "eval_index": i, "seed": int(s_), "reward": float(r_),
                                             "length": int(l_)})
                if res.mean_reward > best_mean:
                    best_mean = float(res.mean_reward)
                    best_info = dict(entry)
                    save_checkpoint(out / "checkpoints" / "best.pt", agent=agent, replay_buffer=buffer,
                                    episode=episode, global_step=global_step, epsilon=epsilon, config=cfg,
                                    training_history={"eval_curve": eval_curve},
                                    extra={"best_eval_mean_reward": best_mean, "arm": phase.get("arm", "B1ext"),
                                           "seed": seed, "selection": "validation eval mean (100 greedy eps)"})
            if global_step >= max_env_steps:
                budget_interrupted = True
                break
            done = bool(terminated or truncated)

        history["episode"].append(episode)
        history["episode_reward"].append(float(total_reward))
        history["episode_length"].append(int(steps))
        history["epsilon"].append(float(eps_at_episode_start))
        history["mean_loss"].append(float(np.mean(losses)) if losses else float("nan"))
        history["mean_q_value"].append(float(np.mean(q_means)) if q_means else float("nan"))
        history["mean_target_q_value"].append(float(np.mean(target_means)) if target_means else float("nan"))
        history["mean_td_error_abs"].append(float(np.mean(td_abs)) if td_abs else float("nan"))
        history["mean_grad_norm_before_clip"].append(float(np.mean(grads)) if grads else float("nan"))
        history["grad_clipped_fraction"].append(clipped / updates if updates else float("nan"))
        history["global_step"].append(int(global_step))
        history["budget_interrupted"].append(bool(budget_interrupted))

    env.close()
    final_entry = eval_curve[-1] if eval_curve else {}
    save_checkpoint(out / "checkpoints" / "final.pt", agent=agent, replay_buffer=buffer,
                    episode=episode, global_step=global_step,
                    epsilon=linear_epsilon(global_step - 1, start=epsilon_start, end=epsilon_end,
                                           decay_steps=epsilon_decay_steps),
                    config=cfg, training_history={"eval_curve": eval_curve},
                    extra={"arm": phase.get("arm", "B1ext"), "seed": seed})
    save_yaml(cfg, out / "config_used.yaml")
    with (out / "eval_records.jsonl").open("w", encoding="utf-8") as f:
        for row in eval_record_rows:
            f.write(json.dumps(row) + "\n")

    summary = {"arm": phase.get("arm", "B1ext"), "seed": seed, "config": cfg,
               "config_sha256": config_hash(cfg), "source_sha256": source_hashes(),
               "total_env_steps": int(global_step), "total_updates": int(agent.total_updates),
               "num_episodes": int(episode), "wall_seconds": float(time.time() - t0),
               "best_eval": best_info, "final_eval": final_entry, "eval_curve": eval_curve,
               "history": history,
               "protocol": {"max_env_steps": max_env_steps, "eval_every_steps": eval_every_steps,
                            "eval_episodes": eval_episodes, "eval_seeds": eval_seeds,
                            "success_threshold": 475,
                            "epsilon_schedule": f"linear step {epsilon_start}->{epsilon_end} over {epsilon_decay_steps} steps, floor {epsilon_end}",
                            "epsilon_decay_steps": epsilon_decay_steps},
               "epsilon_spotchecks": {str(t): linear_epsilon(t, start=epsilon_start, end=epsilon_end,
                                                             decay_steps=epsilon_decay_steps)
                                      for t in (0, 10000, 19999, 20000, 20001, 99999)}}
    save_json(summary, out / "train_summary.json")
    print(f"[phase11-extended] arm={summary['arm']} seed={seed} steps={global_step} "
          f"best={best_info.get('mean_reward')} final={final_entry.get('mean_reward')} "
          f"wall={summary['wall_seconds']:.1f}s -> {out}", flush=True)
    return summary


def _run_from_path(config_path: str) -> dict[str, Any]:
    cfg = load_yaml(config_path)
    meta = cfg.get("phase11_extended", {})
    root = Path(__file__).resolve().parents[1]
    out_dir = root / meta.get("output_dir", f"experiments/raw/phase11_extended/runs/{meta.get('arm')}_seed{meta.get('seed')}")
    return run_one(cfg, out_dir)


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 11 Track B extended-budget runner")
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--run-all", type=Path, default=None)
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
