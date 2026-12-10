"""Phase 2/3 tests: action selection and DQN agent basics."""

from __future__ import annotations

import numpy as np
import torch

from cartpole_dqn.agent import DQNAgent, DQNConfig


def _make_agent(**kwargs) -> DQNAgent:
    cfg = DQNConfig(**kwargs)
    return DQNAgent(state_dim=4, action_dim=2, hidden_dims=(32, 32), config=cfg, device="cpu", seed=123)


def test_select_action_greedy_is_argmax() -> None:
    agent = _make_agent()
    # Force known Q-values by replacing forward
    with torch.no_grad():
        for p in agent.online_net.parameters():
            p.zero_()
    # With zeroed net, both actions equal -> argmax returns 0; test explicit case by patching
    state = np.zeros(4, dtype=np.float32)

    class _Net(torch.nn.Module):
        def forward(self, x):
            return torch.tensor([[0.1, 0.9]])

    agent.online_net = _Net()  # type: ignore[assignment]
    action = agent.select_action(state, epsilon=0.0, greedy=True)
    assert action == 1


def test_select_action_epsilon_one_is_random() -> None:
    agent = _make_agent()
    state = np.zeros(4, dtype=np.float32)
    actions = [agent.select_action(state, epsilon=1.0) for _ in range(200)]
    assert set(actions) == {0, 1}
    # both actions should appear reasonably often
    assert actions.count(0) > 20
    assert actions.count(1) > 20


def test_select_action_epsilon_zero_no_randomness() -> None:
    agent = _make_agent()
    state = np.array([0.1, -0.2, 0.03, 0.04], dtype=np.float32)
    actions = [agent.select_action(state, epsilon=0.0) for _ in range(20)]
    assert len(set(actions)) == 1


def test_select_action_valid_range() -> None:
    agent = _make_agent()
    state = np.random.randn(4).astype(np.float32)
    for eps in [0.0, 0.1, 0.5, 1.0]:
        for _ in range(30):
            a = agent.select_action(state, epsilon=eps)
            assert a in (0, 1)


def test_epsilon_decay_episode_mode() -> None:
    agent = _make_agent(epsilon_start=1.0, epsilon_end=0.05, epsilon_decay_steps=200, epsilon_decay_mode="episode")
    e0 = agent.compute_epsilon(episode=0, env_step=999)
    e200 = agent.compute_epsilon(episode=200, env_step=999)
    e1000 = agent.compute_epsilon(episode=1000, env_step=999)
    assert e0 == pytest_approx(1.0, abs=1e-6)
    assert 0.05 < e200 < 1.0
    assert e1000 >= 0.05
    assert e1000 < e200
    assert e200 == pytest_approx(0.05 + 0.95 * np.exp(-1.0), abs=1e-6)


def test_epsilon_decay_step_mode() -> None:
    agent = _make_agent(epsilon_start=1.0, epsilon_end=0.05, epsilon_decay_steps=200, epsilon_decay_mode="step")
    e = agent.compute_epsilon(episode=999, env_step=200)
    assert e == pytest_approx(0.05 + 0.95 * np.exp(-1.0), abs=1e-6)


def pytest_approx(value: float, abs: float) -> object:  # noqa: A002
    import pytest as _pytest

    return _pytest.approx(value, abs=abs)


def test_target_network_initialized_same_as_online() -> None:
    agent = _make_agent()
    for p_on, p_tgt in zip(agent.online_net.parameters(), agent.target_net.parameters(), strict=True):
        assert torch.equal(p_on, p_tgt)


def test_target_network_params_have_no_grad() -> None:
    agent = _make_agent()
    assert all(not p.requires_grad for p in agent.target_net.parameters())
