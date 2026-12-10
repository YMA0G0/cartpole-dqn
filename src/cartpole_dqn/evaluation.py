"""Evaluation utilities (Phase 4/5)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from cartpole_dqn.agent import DQNAgent
from cartpole_dqn.environment import make_env, reset_env, step_env


@dataclass(frozen=True)
class EvalResult:
    mean_reward: float
    std_reward: float
    min_reward: float
    max_reward: float
    mean_length: float
    std_length: float
    episode_rewards: list[float]
    episode_lengths: list[int]
    episode_seeds: list[int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "mean_reward": self.mean_reward,
            "std_reward": self.std_reward,
            "min_reward": self.min_reward,
            "max_reward": self.max_reward,
            "mean_length": self.mean_length,
            "std_length": self.std_length,
            "episode_rewards": self.episode_rewards,
            "episode_lengths": self.episode_lengths,
            "episode_seeds": self.episode_seeds,
            "n_episodes": len(self.episode_rewards),
        }

    def per_episode_records(self) -> list[dict[str, Any]]:
        return [
            {
                "episode_index": i,
                "seed": int(seed),
                "reward": float(reward),
                "length": int(length),
            }
            for i, (seed, reward, length) in enumerate(
                zip(self.episode_seeds, self.episode_rewards, self.episode_lengths, strict=True)
            )
        ]


def evaluate_agent(
    agent: DQNAgent,
    *,
    env_id: str = "CartPole-v1",
    episodes: int = 10,
    seeds: list[int] | None = None,
    base_seed: int = 10_000,
    epsilon: float = 0.0,
    max_steps_per_episode: int = 500,
    render_mode: str | None = None,
) -> EvalResult:
    """Evaluate agent greedily (epsilon=0 by default) on a separate env.

    No optimizer updates, no replay-buffer mutation.
    """
    if episodes <= 0:
        raise ValueError("episodes must be > 0")
    if seeds is not None and len(seeds) != episodes:
        raise ValueError("len(seeds) must equal episodes when provided")

    rewards: list[float] = []
    lengths: list[int] = []
    episode_seeds: list[int] = []
    for i in range(episodes):
        ep_seed = int(seeds[i] if seeds is not None else base_seed + i)
        episode_seeds.append(ep_seed)
        env = make_env(env_id, seed=ep_seed, render_mode=render_mode)
        try:
            state, _ = reset_env(env, seed=ep_seed)
            total = 0.0
            steps = 0
            done = False
            while not done and steps < max_steps_per_episode:
                action = agent.select_action(state, epsilon=epsilon, greedy=(epsilon == 0.0))
                next_state, reward, terminated, truncated, _ = step_env(env, action)
                total += reward
                steps += 1
                state = next_state
                done = terminated or truncated
            rewards.append(float(total))
            lengths.append(int(steps))
        finally:
            env.close()

    arr = np.asarray(rewards, dtype=np.float64)
    len_arr = np.asarray(lengths, dtype=np.float64)
    return EvalResult(
        mean_reward=float(arr.mean()),
        std_reward=float(arr.std(ddof=0)),
        min_reward=float(arr.min()),
        max_reward=float(arr.max()),
        mean_length=float(len_arr.mean()),
        std_length=float(len_arr.std(ddof=0)),
        episode_rewards=[float(x) for x in rewards],
        episode_lengths=[int(x) for x in lengths],
        episode_seeds=episode_seeds,
    )
