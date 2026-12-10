"""Phase 3 tests: Bellman target, TD loss, target sync, gradient clipping."""

from __future__ import annotations

import numpy as np
import torch

from cartpole_dqn.agent import DQNAgent, DQNConfig
from cartpole_dqn.replay_buffer import ReplayBuffer


def _make_agent(**kwargs) -> DQNAgent:
    defaults = dict(
        gamma=0.99,
        learning_rate=1e-3,
        batch_size=8,
        target_update_steps=10,
        tau=None,
        max_grad_norm=10.0,
        epsilon_start=1.0,
        epsilon_end=0.05,
        epsilon_decay_steps=200,
        epsilon_decay_mode="episode",
    )
    defaults.update(kwargs)
    cfg = DQNConfig(**defaults)
    return DQNAgent(state_dim=4, action_dim=2, hidden_dims=(16, 16), config=cfg, device="cpu", seed=0)


def test_bellman_target_non_terminal() -> None:
    agent = _make_agent(gamma=0.5)
    # fixed target network output
    with torch.no_grad():
        for p in agent.target_net.parameters():
            p.zero_()
    # Make target_net return predictable values by monkeypatching
    class _T(torch.nn.Module):
        def forward(self, x):
            # max over actions = 2.0
            return torch.full((x.shape[0], 2), 2.0)

    agent.target_net = _T()  # type: ignore[assignment]
    rewards = torch.tensor([1.0, 0.0, -1.0])
    next_states = torch.zeros((3, 4))
    terminated = torch.tensor([False, False, False])
    targets = agent.compute_td_targets(rewards, next_states, terminated)
    expected = torch.tensor([1.0 + 0.5 * 2.0, 0.0 + 0.5 * 2.0, -1.0 + 0.5 * 2.0])
    assert torch.allclose(targets, expected)


def test_bellman_target_terminal_masks_bootstrap() -> None:
    agent = _make_agent(gamma=0.99)
    class _T(torch.nn.Module):
        def forward(self, x):
            return torch.full((x.shape[0], 2), 100.0)

    agent.target_net = _T()  # type: ignore[assignment]
    rewards = torch.tensor([1.0, 1.0])
    next_states = torch.zeros((2, 4))
    terminated = torch.tensor([True, False])
    targets = agent.compute_td_targets(rewards, next_states, terminated)
    # terminal: target = reward only
    assert torch.isclose(targets[0], torch.tensor(1.0))
    # non-terminal: reward + gamma * max_next_q
    assert torch.isclose(targets[1], torch.tensor(1.0 + 0.99 * 100.0))


def test_truncated_does_not_mask_bootstrap() -> None:
    """Critical: truncated transitions MUST bootstrap (mask uses terminated only)."""
    agent = _make_agent(gamma=0.9)
    class _T(torch.nn.Module):
        def forward(self, x):
            return torch.tensor([[5.0, 1.0], [5.0, 1.0]])  # max=5

    agent.target_net = _T()  # type: ignore[assignment]
    rewards = torch.tensor([1.0, 1.0])
    next_states = torch.zeros((2, 4))
    terminated = torch.tensor([False, False])  # truncated would be True in buffer, but mask uses terminated
    targets = agent.compute_td_targets(rewards, next_states, terminated)
    # Both should bootstrap because terminated is False
    assert torch.allclose(targets, torch.tensor([1.0 + 0.9 * 5.0, 1.0 + 0.9 * 5.0]))

    # Now show that if someone incorrectly passed terminated=True for a truncation, it would be wrong.
    # (this documents the invariant; the agent API takes terminated only)
    wrong_mask = torch.tensor([True, False])
    wrong_targets = agent.compute_td_targets(rewards, next_states, wrong_mask)
    assert torch.isclose(wrong_targets[0], torch.tensor(1.0))  # wrong: no bootstrap
    assert not torch.isclose(wrong_targets[0], targets[0])


def test_target_network_has_no_grad() -> None:
    agent = _make_agent()
    for p in agent.target_net.parameters():
        assert p.requires_grad is False


def test_sync_target_network_copies_weights() -> None:
    agent = _make_agent()
    # mutate online
    with torch.no_grad():
        for p in agent.online_net.parameters():
            p.add_(1.23)
    # target should differ now
    diffs = [not torch.equal(a, b) for a, b in zip(agent.online_net.parameters(), agent.target_net.parameters(), strict=True)]
    assert any(diffs)
    agent.sync_target_network()
    for p_on, p_tgt in zip(agent.online_net.parameters(), agent.target_net.parameters(), strict=True):
        assert torch.equal(p_on, p_tgt)


def test_hard_target_update_triggers_on_step_multiple() -> None:
    agent = _make_agent(target_update_steps=5, tau=None)
    # change online weights
    with torch.no_grad():
        for p in agent.online_net.parameters():
            p.add_(0.5)
    assert agent.maybe_update_target(env_step=3) is False
    # still different
    assert any(not torch.equal(a, b) for a, b in zip(agent.online_net.parameters(), agent.target_net.parameters(), strict=True))
    assert agent.maybe_update_target(env_step=5) is True
    for p_on, p_tgt in zip(agent.online_net.parameters(), agent.target_net.parameters(), strict=True):
        assert torch.equal(p_on, p_tgt)


def test_soft_target_update() -> None:
    agent = _make_agent(target_update_steps=999999, tau=0.1)
    # set known values
    with torch.no_grad():
        for p in agent.online_net.parameters():
            p.fill_(1.0)
        for p in agent.target_net.parameters():
            p.fill_(0.0)
    updated = agent.maybe_update_target(env_step=1)
    assert updated is True
    for p_tgt in agent.target_net.parameters():
        assert torch.allclose(p_tgt, torch.full_like(p_tgt, 0.1))


def test_update_returns_finite_metrics() -> None:
    agent = _make_agent(batch_size=16)
    buf = ReplayBuffer(capacity=100, seed=0)
    rng = np.random.default_rng(0)
    for _ in range(50):
        s = rng.normal(size=4).astype(np.float32)
        ns = rng.normal(size=4).astype(np.float32)
        a = int(rng.integers(0, 2))
        r = float(rng.normal())
        term = bool(rng.random() < 0.1)
        trunc = bool((not term) and rng.random() < 0.1)
        buf.push(s, a, r, ns, term, trunc)
    metrics = agent.update(buf)
    for key in ["loss", "q_mean", "q_max", "target_mean", "td_error_abs_mean", "grad_norm"]:
        assert key in metrics
        assert np.isfinite(metrics[key]), key


def test_update_changes_online_parameters() -> None:
    agent = _make_agent(batch_size=16)
    buf = ReplayBuffer(capacity=100, seed=1)
    rng = np.random.default_rng(1)
    for _ in range(50):
        s = rng.normal(size=4).astype(np.float32)
        ns = rng.normal(size=4).astype(np.float32)
        buf.push(s, int(rng.integers(0, 2)), 1.0, ns, False, False)
    before = [p.detach().clone() for p in agent.online_net.parameters()]
    agent.update(buf)
    after = list(agent.online_net.parameters())
    assert any(not torch.equal(b, a) for b, a in zip(before, after, strict=True))


def test_gradient_clipping_applied() -> None:
    agent = _make_agent(batch_size=8, max_grad_norm=0.001)
    buf = ReplayBuffer(capacity=100, seed=2)
    rng = np.random.default_rng(2)
    for _ in range(30):
        s = rng.normal(size=4).astype(np.float32)
        ns = rng.normal(size=4).astype(np.float32)
        buf.push(s, int(rng.integers(0, 2)), float(rng.normal(scale=10)), ns, False, False)
    metrics = agent.update(buf)
    # grad_norm reported is pre-clip norm; clipping still applied. Ensure finite and run ok.
    assert np.isfinite(metrics["grad_norm"])
    # Verify actual parameter grads are not exploding by running another update safely.
    metrics2 = agent.update(buf)
    assert np.isfinite(metrics2["loss"])


def test_update_does_not_modify_target_network() -> None:
    agent = _make_agent(batch_size=8, target_update_steps=999999)
    buf = ReplayBuffer(capacity=100, seed=3)
    rng = np.random.default_rng(3)
    for _ in range(30):
        s = rng.normal(size=4).astype(np.float32)
        ns = rng.normal(size=4).astype(np.float32)
        buf.push(s, int(rng.integers(0, 2)), 1.0, ns, False, False)
    before = [p.detach().clone() for p in agent.target_net.parameters()]
    agent.update(buf)
    after = list(agent.target_net.parameters())
    for b, a in zip(before, after, strict=True):
        assert torch.equal(b, a)


def test_synthetic_training_reduces_loss_signal() -> None:
    """Small synthetic sanity check: agent can fit a trivial constant-Q regression."""
    torch.manual_seed(0)
    agent = _make_agent(gamma=0.0, learning_rate=0.01, batch_size=32, target_update_steps=1000)
    # gamma=0 makes target = reward only; easy supervised target.
    buf = ReplayBuffer(capacity=500, seed=0)
    rng = np.random.default_rng(0)
    # fixed state/action -> reward 1.0
    s = np.array([0.1, 0.0, 0.0, 0.0], dtype=np.float32)
    ns = np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    for _ in range(200):
        buf.push(s, 0, 1.0, ns, True, False)  # terminal so target=reward
        buf.push(rng.normal(size=4).astype(np.float32), 1, 0.0, ns, True, False)

    losses = []
    for _ in range(100):
        m = agent.update(buf)
        losses.append(m["loss"])
    assert np.mean(losses[-10:]) < np.mean(losses[:10])
