"""Phase 1 tests: environment interface and random baseline."""

from __future__ import annotations

import numpy as np

from cartpole_dqn.environment import (
    ACTION_NAMES,
    STATE_NAMES,
    get_env_spec,
    make_env,
    reset_env,
    run_random_policy,
    step_env,
)


def test_env_spec_cartpole_v1() -> None:
    env = make_env("CartPole-v1", seed=0)
    spec = get_env_spec(env, "CartPole-v1")
    env.close()
    assert spec.env_id == "CartPole-v1"
    assert spec.state_dim == 4
    assert spec.action_dim == 2
    assert len(spec.observation_low) == 4
    assert len(spec.observation_high) == 4
    assert spec.max_episode_steps == 500
    assert spec.state_names == STATE_NAMES


def test_reset_returns_float32_obs_and_info() -> None:
    env = make_env("CartPole-v1", seed=123)
    obs, info = reset_env(env, seed=123)
    env.close()
    assert isinstance(obs, np.ndarray)
    assert obs.shape == (4,)
    assert obs.dtype == np.float32
    assert isinstance(info, dict)


def test_step_returns_five_values_with_types() -> None:
    env = make_env("CartPole-v1", seed=0)
    reset_env(env, seed=0)
    obs, reward, terminated, truncated, info = step_env(env, 0)
    env.close()
    assert obs.shape == (4,)
    assert obs.dtype == np.float32
    assert isinstance(reward, float)
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)
    assert isinstance(info, dict)
    assert reward == 1.0


def test_seeding_reproducible_reset() -> None:
    env1 = make_env("CartPole-v1", seed=99)
    obs1, _ = reset_env(env1, seed=99)
    env1.close()
    env2 = make_env("CartPole-v1", seed=99)
    obs2, _ = reset_env(env2, seed=99)
    env2.close()
    np.testing.assert_allclose(obs1, obs2)


def test_action_names() -> None:
    assert ACTION_NAMES == {0: "push_left", 1: "push_right"}


def test_random_policy_runs_and_returns_metrics() -> None:
    result = run_random_policy(env_id="CartPole-v1", episodes=5, seed=7)
    assert result["episodes"] == 5
    assert len(result["episode_rewards"]) == 5
    assert len(result["episode_lengths"]) == 5
    assert len(result["termination_reasons"]) == 5
    assert result["mean_reward"] >= result["min_reward"]
    assert result["max_reward"] >= result["mean_reward"]
    assert all(r >= 1.0 for r in result["episode_rewards"])
    assert all(length >= 1 for length in result["episode_lengths"])


def test_random_policy_reproducible_with_same_seed() -> None:
    r1 = run_random_policy(env_id="CartPole-v1", episodes=3, seed=123)
    r2 = run_random_policy(env_id="CartPole-v1", episodes=3, seed=123)
    assert r1["episode_rewards"] == r2["episode_rewards"]
    assert r1["episode_lengths"] == r2["episode_lengths"]
