"""Training pipeline (Phase 4)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from cartpole_dqn.agent import DQNAgent, DQNConfig
from cartpole_dqn.checkpoint import save_checkpoint
from cartpole_dqn.environment import make_env, reset_env, step_env
from cartpole_dqn.evaluation import evaluate_agent
from cartpole_dqn.instrumentation import InstrumentationConfig, InstrumentationWriter
from cartpole_dqn.replay_buffer import ReplayBuffer
from cartpole_dqn.utils import (
    ensure_dir,
    env_metadata,
    save_json,
    save_yaml,
    set_global_seed,
    utc_now_iso,
)


def _nanmean(values: list[float]) -> float:
    if not values:
        return float("nan")
    arr = np.asarray(values, dtype=np.float64)
    return float(np.nanmean(arr))


def train_dqn(config: dict[str, Any]) -> dict[str, Any]:
    """Run DQN training from a config dict. Returns history/summary."""
    project = config.get("project", {})
    env_cfg = config.get("environment", {})
    agent_cfg = config.get("agent", {})
    buf_cfg = config.get("replay_buffer", {})
    exp_cfg = config.get("exploration", {})
    train_cfg = config.get("training", {})
    instrumentation_cfg = InstrumentationConfig.from_dict(config.get("instrumentation"))

    seed = int(project.get("seed", 42))
    env_id = str(env_cfg.get("env_id", project.get("env_id", "CartPole-v1")))
    set_global_seed(seed)

    from cartpole_dqn.utils import get_device
    device = get_device(str(train_cfg.get("device", "auto")))

    env = make_env(env_id, seed=seed)
    eval_env_id = env_id

    state_dim = int(env.observation_space.shape[0])  # type: ignore[attr-defined]
    action_dim = int(env.action_space.n)  # type: ignore[attr-defined]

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
        # Phase 10D-B isolated treatment; absent key preserves Phase 4 default.
        initialization=str(agent_cfg.get("initialization", "default")),
        # Phase 11 B2; absent key preserves standard DQN target.
        double_dqn=bool(agent_cfg.get("double_dqn", False)),
        # Phase 11B-S1: loss type ("mse" or "huber")
        loss_type=str(agent_cfg.get("loss_type", "mse")),
    )
    hidden_dims = tuple(int(x) for x in agent_cfg.get("hidden_dims", [128, 128]))
    agent = DQNAgent(
        state_dim=state_dim,
        action_dim=action_dim,
        hidden_dims=hidden_dims,
        config=dqn_config,
        device=device,
        seed=seed,
    )

    buffer = ReplayBuffer(int(buf_cfg.get("capacity", 10000)), seed=seed)
    min_buffer_size = int(buf_cfg.get("min_size", 1000))
    num_episodes = int(train_cfg.get("num_episodes", 600))
    max_steps = int(train_cfg.get("max_steps_per_episode", 500))
    eval_every = int(train_cfg.get("eval_every_episodes", 50))
    eval_episodes = int(train_cfg.get("eval_episodes", 10))
    log_every = int(train_cfg.get("log_every_episodes", 10))
    save_every = int(train_cfg.get("save_every_episodes", 100))
    checkpoint_dir = Path(str(train_cfg.get("checkpoint_dir", "checkpoints")))
    results_dir = Path(str(train_cfg.get("results_dir", "experiments/raw")))
    ensure_dir(checkpoint_dir)
    ensure_dir(results_dir)

    # Instrumentation is observational only: off by default.
    if instrumentation_cfg.enabled:
        if not str(instrumentation_cfg.output_dir):
            instrumentation_cfg.output_dir = str(results_dir / "instrumentation")
        if not str(instrumentation_cfg.run_name):
            instrumentation_cfg.run_name = "instrumented_run"
    instrumentation_writer = InstrumentationWriter.create(instrumentation_cfg) if instrumentation_cfg.enabled else None

    history: dict[str, list[Any]] = {
        "episode": [],
        "episode_reward": [],
        "episode_length": [],
        "epsilon": [],
        "mean_loss": [],
        "eval_mean_reward": [],
        "eval_std_reward": [],
        "eval_episode": [],
        "global_step": [],
        # Phase 10B diagnostics (aggregated per episode; no RNG/math changes)
        "mean_q_value": [],
        "mean_target_q_value": [],
        "mean_td_error": [],
        "mean_td_error_abs": [],
        "mean_grad_norm_before_clip": [],
        "mean_grad_norm_after_clip": [],
        "grad_clipped_fraction": [],
        "updates_per_episode": [],
        "replay_size": [],
        "eval_episode_rewards": [],
        "eval_episode_lengths": [],
        "eval_episode_seeds": [],
    }

    global_step = 0
    best_eval = -float("inf")

    for episode in range(1, num_episodes + 1):
        state, _ = reset_env(env, seed=seed + episode)
        epsilon = agent.compute_epsilon(episode=episode, env_step=global_step)
        total_reward = 0.0
        losses: list[float] = []
        q_means: list[float] = []
        target_means: list[float] = []
        td_means: list[float] = []
        td_abs_means: list[float] = []
        grad_norms_before: list[float] = []
        grad_norms_after: list[float] = []
        clipped_count = 0
        updates_this_episode = 0
        done = False
        steps = 0

        while not done and steps < max_steps:
            action = agent.select_action(state, epsilon=epsilon)
            next_state, reward, terminated, truncated, _ = step_env(env, action)
            done_flag = terminated or truncated
            buffer.push(state, action, reward, next_state, terminated, truncated)
            state = next_state
            total_reward += reward
            steps += 1
            global_step += 1
            agent.total_env_steps = global_step

            if len(buffer) >= min_buffer_size:
                metrics = agent.update(buffer, return_diagnostics=instrumentation_writer is not None)
                updates_this_episode += 1
                losses.append(float(metrics["loss"]))
                q_means.append(float(metrics["q_mean"]))
                target_means.append(float(metrics["target_mean"]))
                td_means.append(float(metrics["td_error_mean"]))
                td_abs_means.append(float(metrics["td_error_abs_mean"]))
                grad_norms_before.append(float(metrics["grad_norm_before_clip"]))
                grad_norms_after.append(float(metrics["grad_norm_after_clip"]))
                clipped_count += int(bool(metrics["grad_clipped"]))

                if instrumentation_writer is not None:
                    instrumentation_writer.maybe_write_update(
                        int(metrics["update_index"]),
                        {
                            "timestamp_utc": utc_now_iso(),
                            "episode": episode,
                            "env_step": global_step,
                            "update_index": int(metrics["update_index"]),
                            "epsilon": float(epsilon),
                            **buffer.diagnostics_snapshot(),
                            **{k: (bool(v) if isinstance(v, (bool, np.bool_)) else float(v) if isinstance(v, (int, float, np.floating, np.integer)) else v) for k, v in metrics.items()},
                        },
                    )

                sync_info = agent.maybe_update_target(env_step=global_step, return_diagnostics=instrumentation_writer is not None)
                if instrumentation_writer is not None and isinstance(sync_info, dict) and sync_info.get("updated"):
                    instrumentation_writer.write_target_sync(
                        {
                            "timestamp_utc": utc_now_iso(),
                            "episode": episode,
                            "update_index": int(agent.total_updates),
                            **sync_info,
                        }
                    )

            done = done_flag

        mean_loss = float(np.mean(losses)) if losses else float("nan")
        history["episode"].append(episode)
        history["episode_reward"].append(float(total_reward))
        history["episode_length"].append(int(steps))
        history["epsilon"].append(float(epsilon))
        history["mean_loss"].append(mean_loss)
        history["global_step"].append(int(global_step))
        history["mean_q_value"].append(_nanmean(q_means))
        history["mean_target_q_value"].append(_nanmean(target_means))
        history["mean_td_error"].append(_nanmean(td_means))
        history["mean_td_error_abs"].append(_nanmean(td_abs_means))
        history["mean_grad_norm_before_clip"].append(_nanmean(grad_norms_before))
        history["mean_grad_norm_after_clip"].append(_nanmean(grad_norms_after))
        history["grad_clipped_fraction"].append(float(clipped_count / updates_this_episode) if updates_this_episode else float("nan"))
        history["updates_per_episode"].append(int(updates_this_episode))
        history["replay_size"].append(int(len(buffer)))

        if instrumentation_writer is not None:
            instrumentation_writer.maybe_write_episode(
                episode,
                {
                    "timestamp_utc": utc_now_iso(),
                    "episode": episode,
                    "global_step": global_step,
                    "epsilon": float(epsilon),
                    "episode_reward": float(total_reward),
                    "episode_length": int(steps),
                    "mean_loss": mean_loss,
                    "mean_q_value": history["mean_q_value"][-1],
                    "mean_target_q_value": history["mean_target_q_value"][-1],
                    "mean_td_error": history["mean_td_error"][-1],
                    "mean_td_error_abs": history["mean_td_error_abs"][-1],
                    "mean_grad_norm_before_clip": history["mean_grad_norm_before_clip"][-1],
                    "mean_grad_norm_after_clip": history["mean_grad_norm_after_clip"][-1],
                    "grad_clipped_fraction": history["grad_clipped_fraction"][-1],
                    "updates_per_episode": int(updates_this_episode),
                    **buffer.diagnostics_snapshot(),
                    "online_target_param_l2_distance": float(agent.online_target_param_l2_distance()),
                },
            )

        if episode % eval_every == 0 or episode == 1 or episode == num_episodes:
            eval_result = evaluate_agent(
                agent,
                env_id=eval_env_id,
                episodes=eval_episodes,
                base_seed=10_000 + seed,
                epsilon=0.0,
                max_steps_per_episode=max_steps,
            )
            history["eval_episode"].append(episode)
            history["eval_mean_reward"].append(eval_result.mean_reward)
            history["eval_std_reward"].append(eval_result.std_reward)
            history["eval_episode_rewards"].append(list(eval_result.episode_rewards))
            history["eval_episode_lengths"].append(list(eval_result.episode_lengths))
            history["eval_episode_seeds"].append(list(eval_result.episode_seeds))

            if instrumentation_writer is not None:
                eval_records = []
                for rec in eval_result.per_episode_records():
                    eval_records.append(
                        {
                            "timestamp_utc": utc_now_iso(),
                            "training_episode": episode,
                            "global_step": global_step,
                            **rec,
                        }
                    )
                instrumentation_writer.write_eval_episodes(eval_records)

            if eval_result.mean_reward > best_eval:
                best_eval = eval_result.mean_reward
                save_checkpoint(
                    checkpoint_dir / "best.pt",
                    agent=agent,
                    replay_buffer=buffer,
                    episode=episode,
                    global_step=global_step,
                    epsilon=epsilon,
                    config=config,
                    training_history=history,
                    extra={"best_eval_mean_reward": best_eval},
                )

        if episode % save_every == 0 or episode == num_episodes:
            save_checkpoint(
                checkpoint_dir / f"episode_{episode:05d}.pt",
                agent=agent,
                replay_buffer=buffer,
                episode=episode,
                global_step=global_step,
                epsilon=epsilon,
                config=config,
                training_history=history,
            )

        if episode % log_every == 0 or episode == 1 or episode == num_episodes:
            last_eval = history["eval_mean_reward"][-1] if history["eval_mean_reward"] else None
            print(
                f"ep={episode:4d} reward={total_reward:7.2f} len={steps:3d} eps={epsilon:.3f} "
                f"loss={mean_loss:.5f} buffer={len(buffer):5d} eval={last_eval}"
            )

    env.close()

    summary = {
        "config": config,
        "metadata": env_metadata(),
        "device": str(device),
        "state_dim": state_dim,
        "action_dim": action_dim,
        "num_parameters": agent.online_net.num_parameters,
        "best_eval_mean_reward": best_eval,
        "final_episode_reward": history["episode_reward"][-1] if history["episode_reward"] else None,
        "final_eval_mean_reward": history["eval_mean_reward"][-1] if history["eval_mean_reward"] else None,
        "total_env_steps": global_step,
        "instrumentation": instrumentation_writer.summary() if instrumentation_writer is not None else {"enabled": False},
        "history": history,
    }
    save_json(summary, results_dir / "train_summary.json")
    save_yaml(config, results_dir / "config_used.yaml")
    return summary
