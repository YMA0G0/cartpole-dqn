"""Phase 0 smoke tests: imports, env, torch forward pass."""

from __future__ import annotations

import gymnasium as gym
import torch

from cartpole_dqn import (
    agent,
    environment,
    network,
    replay_buffer,
    utils,
)


def test_package_imports() -> None:
    assert hasattr(utils, "set_global_seed")
    assert hasattr(environment, "make_env")
    assert hasattr(replay_buffer, "ReplayBuffer")
    assert hasattr(network, "QNetwork")
    assert hasattr(agent, "DQNAgent")


def test_gymnasium_cartpole_reset_step() -> None:
    env = gym.make("CartPole-v1")
    obs, info = env.reset(seed=0)
    assert obs.shape == (4,)
    assert isinstance(info, dict)
    action = env.action_space.sample()
    obs2, reward, terminated, truncated, info2 = env.step(action)
    assert obs2.shape == (4,)
    assert isinstance(reward, float)
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)
    assert isinstance(info2, dict)
    env.close()


def test_torch_forward_pass() -> None:
    net = network.build_preset_network("shallow", state_dim=4, action_dim=2)
    x = torch.randn(8, 4)
    y = net(x)
    assert y.shape == (8, 2)
    assert torch.isfinite(y).all()


def test_device_resolution_cpu() -> None:
    dev = utils.get_device("cpu")
    assert dev.type == "cpu"
