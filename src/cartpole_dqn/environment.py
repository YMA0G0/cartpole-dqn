"""CartPole environment helpers (Phase 1)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import gymnasium as gym
import numpy as np

STATE_NAMES = ("cart_position", "cart_velocity", "pole_angle", "pole_angular_velocity")
STATE_DESCRIPTIONS = {
    "cart_position": "Horizontal position of the cart on the track (x).",
    "cart_velocity": "Velocity of the cart (dx/dt).",
    "pole_angle": "Angle of the pole from vertical (theta), radians; positive leans right.",
    "pole_angular_velocity": "Angular velocity of the pole (dtheta/dt), radians/sec.",
}
ACTION_NAMES = {0: "push_left", 1: "push_right"}


@dataclass(frozen=True)
class EnvSpec:
    env_id: str
    state_dim: int
    action_dim: int
    observation_low: tuple[float, ...]
    observation_high: tuple[float, ...]
    max_episode_steps: int | None
    reward_description: str
    termination_description: str
    truncation_description: str
    state_names: tuple[str, ...] = STATE_NAMES

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def make_env(
    env_id: str = "CartPole-v1",
    *,
    seed: int | None = None,
    render_mode: str | None = None,
) -> gym.Env:
    """Create a Gymnasium env. Optionally reset with seed for determinism."""
    env = gym.make(env_id, render_mode=render_mode)
    if seed is not None:
        # gymnasium recommends seeding via reset; also seed action space for sampling.
        env.reset(seed=seed)
        env.action_space.seed(seed)
    return env


def get_env_spec(env: gym.Env, env_id: str = "CartPole-v1") -> EnvSpec:
    obs_space = env.observation_space
    act_space = env.action_space
    if not isinstance(obs_space, gym.spaces.Box):
        raise TypeError(f"Expected Box observation space, got {type(obs_space)!r}")
    if not isinstance(act_space, gym.spaces.Discrete):
        raise TypeError(f"Expected Discrete action space, got {type(act_space)!r}")
    return EnvSpec(
        env_id=env_id,
        state_dim=int(obs_space.shape[0]),
        action_dim=int(act_space.n),
        observation_low=tuple(float(x) for x in obs_space.low),
        observation_high=tuple(float(x) for x in obs_space.high),
        max_episode_steps=getattr(env.spec, "max_episode_steps", None) if env.spec else None,
        reward_description="+1 for every step taken, including the termination step (Gymnasium CartPole).",
        termination_description=(
            "Episode ends (terminated=True) when pole angle exceeds ~±12 degrees (±0.2095 rad) "
            "or cart position exceeds ±2.4 (failure state)."
        ),
        truncation_description=(
            "Episode ends (truncated=True) when max_episode_steps is reached (time limit), "
            "not a failure terminal state. Bootstrap masking in DQN must use terminated only."
        ),
    )


def reset_env(env: gym.Env, *, seed: int | None = None) -> tuple[np.ndarray, dict[str, Any]]:
    obs, info = env.reset(seed=seed)
    return np.asarray(obs, dtype=np.float32), dict(info)


def step_env(env: gym.Env, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
    obs, reward, terminated, truncated, info = env.step(int(action))
    return (
        np.asarray(obs, dtype=np.float32),
        float(reward),
        bool(terminated),
        bool(truncated),
        dict(info),
    )


def run_random_policy(
    *,
    env_id: str = "CartPole-v1",
    episodes: int = 10,
    seed: int = 42,
    max_steps_per_episode: int | None = None,
) -> dict[str, Any]:
    """Run a random policy baseline and return metrics."""
    if episodes <= 0:
        raise ValueError("episodes must be > 0")
    env = make_env(env_id, seed=seed)
    spec = get_env_spec(env, env_id=env_id)
    max_steps = max_steps_per_episode or spec.max_episode_steps or 500

    episode_rewards: list[float] = []
    episode_lengths: list[int] = []
    termination_reasons: list[str] = []
    for ep in range(episodes):
        obs, _ = reset_env(env, seed=seed + ep)
        total = 0.0
        steps = 0
        terminated = False
        truncated = False
        while not (terminated or truncated) and steps < max_steps:
            action = int(env.action_space.sample())
            obs, reward, terminated, truncated, _info = step_env(env, action)
            total += reward
            steps += 1
        episode_rewards.append(float(total))
        episode_lengths.append(int(steps))
        if terminated:
            termination_reasons.append("terminated")
        elif truncated:
            termination_reasons.append("truncated")
        else:
            termination_reasons.append("max_steps_reached")

    env.close()
    rewards = np.asarray(episode_rewards, dtype=np.float64)
    lengths = np.asarray(episode_lengths, dtype=np.float64)
    return {
        "env_id": env_id,
        "policy": "random",
        "seed": seed,
        "episodes": episodes,
        "max_steps_per_episode": max_steps,
        "episode_rewards": episode_rewards,
        "episode_lengths": episode_lengths,
        "termination_reasons": termination_reasons,
        "mean_reward": float(rewards.mean()),
        "std_reward": float(rewards.std(ddof=0)),
        "min_reward": float(rewards.min()),
        "max_reward": float(rewards.max()),
        "mean_length": float(lengths.mean()),
        "std_length": float(lengths.std(ddof=0)),
        "state_names": list(STATE_NAMES),
        "action_names": ACTION_NAMES,
        "spec": spec.to_dict(),
    }
