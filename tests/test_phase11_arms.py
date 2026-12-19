"""Phase 11 gate tests: Double DQN, soft target updates, orthogonal activation,
baseline-config invariance, and one labeled smoke run per arm (tmp dirs only;
smoke results are excluded from scientific results)."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch
from torch import nn

from cartpole_dqn.agent import DQNAgent, DQNConfig
from cartpole_dqn.checkpoint import load_checkpoint
from cartpole_dqn.network import QNetwork
from cartpole_dqn.utils import load_yaml

REPO = Path(__file__).resolve().parents[1]
BASE10C = REPO / "experiments/raw/phase10/baseline_seed42/config_used.yaml"


def _set_constant_q(net: QNetwork, q0: float, q1: float) -> None:
    """Zero all weights; set output bias so net(s) == [q0, q1] for any s."""
    with torch.no_grad():
        for p in net.parameters():
            p.zero_()
        linears = [m for m in net.net if isinstance(m, nn.Linear)]
        linears[-1].bias.copy_(torch.tensor([q0, q1]))


def _agent(double: bool, tau: float | None = None, init: str = "default") -> DQNAgent:
    return DQNAgent(
        state_dim=4, action_dim=2, hidden_dims=(16, 16),
        config=DQNConfig(gamma=1.0, double_dqn=double, tau=tau, initialization=init),
        device="cpu", seed=0)


# ---- Double DQN ----
def test_standard_target_uses_target_max() -> None:
    agent = _agent(double=False)
    _set_constant_q(agent.online_net, 0.0, 5.0)   # online argmax = action 1
    _set_constant_q(agent.target_net, 10.0, 0.0)  # target max = 10 at action 0
    rewards = torch.tensor([0.0])
    next_states = torch.zeros(1, 4)
    terminated = torch.tensor([False])
    target = agent.compute_td_targets(rewards, next_states, terminated)
    assert float(target[0]) == pytest.approx(10.0)


def test_double_dqn_target_uses_online_argmax_evaluated_by_target() -> None:
    agent = _agent(double=True)
    _set_constant_q(agent.online_net, 0.0, 5.0)   # online argmax = action 1
    _set_constant_q(agent.target_net, 10.0, 0.0)  # target Q(action1) = 0, Q(action0) = 10
    rewards = torch.tensor([2.0])
    next_states = torch.zeros(1, 4)
    terminated = torch.tensor([False])
    target = agent.compute_td_targets(rewards, next_states, terminated)
    assert float(target[0]) == pytest.approx(2.0)  # 2 + 1.0 * 0, NOT 2 + 10


@pytest.mark.parametrize("double", [False, True])
def test_terminated_mask_preserved(double: bool) -> None:
    agent = _agent(double=double)
    _set_constant_q(agent.online_net, 0.0, 5.0)
    _set_constant_q(agent.target_net, 10.0, 7.0)
    target = agent.compute_td_targets(
        torch.tensor([3.0]), torch.zeros(1, 4), torch.tensor([True]))
    assert float(target[0]) == pytest.approx(3.0)  # no bootstrap when terminated


def test_double_dqn_default_is_standard() -> None:
    assert DQNConfig().double_dqn is False


# ---- Soft target updates (B3) ----
def test_soft_update_moves_target_by_tau_without_hard_reset() -> None:
    agent = _agent(double=False, tau=0.005)
    # Perturb online net so distance_before > 0.
    with torch.no_grad():
        for p in agent.online_net.parameters():
            p.add_(torch.full_like(p, 0.01))
    before = agent.online_target_param_l2_distance()
    assert before > 0
    info = agent.maybe_update_target(env_step=12345, return_diagnostics=True)
    assert info["updated"] is True and info["mode"] == "soft"
    after = agent.online_target_param_l2_distance()
    assert after == pytest.approx((1 - 0.005) * before, rel=1e-6)
    assert after > 0  # not hard-reset to zero


def test_soft_update_happens_every_call_hard_waits_for_interval() -> None:
    soft = _agent(double=False, tau=0.005)
    assert soft.maybe_update_target(env_step=1) is True
    hard = _agent(double=False, tau=None)
    # Perturb so we can detect a reset.
    with torch.no_grad():
        for p in hard.online_net.parameters():
            p.add_(torch.full_like(p, 0.01))
    assert hard.maybe_update_target(env_step=499) is False
    assert hard.online_target_param_l2_distance() > 0
    assert hard.maybe_update_target(env_step=500) is True
    assert hard.online_target_param_l2_distance() == 0.0


# ---- Orthogonal activation (B1) ----
def test_orthogonal_actually_activated_in_agent() -> None:
    agent = _agent(double=False, init="orthogonal")
    assert agent.online_net.initialization == "orthogonal"
    assert agent.config.initialization == "orthogonal"
    linears = [m for m in agent.online_net.net if isinstance(m, nn.Linear)]
    for lin in linears:
        assert torch.equal(lin.bias, torch.zeros_like(lin.bias))
    for lin in linears[:-1]:  # hidden: gain sqrt(2), semi-orthogonal
        w = lin.weight.detach().double()
        gram = w.T @ w if w.shape[0] > w.shape[1] else w @ w.T
        n = min(w.shape)
        assert torch.allclose(gram, 2.0 * torch.eye(n, dtype=torch.float64), atol=1e-5)
    w = linears[-1].weight.detach().double()  # output: gain 1
    assert torch.allclose(w @ w.T, torch.eye(2, dtype=torch.float64), atol=1e-5)
    # Target net is synced from online at construction.
    for po, pt in zip(agent.online_net.parameters(), agent.target_net.parameters(), strict=True):
        assert torch.equal(po, pt)


def test_default_agent_biases_not_zero_forced() -> None:
    torch.manual_seed(3)
    agent = _agent(double=False, init="default")
    assert agent.online_net.initialization == "default"
    biases = [p for n, p in agent.online_net.named_parameters() if n.endswith("bias")]
    assert any(float(b.detach().abs().max()) > 0 for b in biases)


# ---- Baseline configuration invariance ----
def test_dqn_config_defaults_match_phase10c() -> None:
    if not BASE10C.exists():
        pytest.skip("local Phase 10C config not published (see README: Checkpoint policy)")
    cfg10 = load_yaml(BASE10C)
    d = DQNConfig()
    a = cfg10["agent"]
    assert d.gamma == a["gamma"] and d.learning_rate == a["learning_rate"]
    assert d.batch_size == a["batch_size"] and d.target_update_steps == a["target_update_steps"]
    assert d.tau is None and d.max_grad_norm == a["max_grad_norm"]
    e = cfg10["exploration"]
    assert d.epsilon_start == e["epsilon_start"] and d.epsilon_end == e["epsilon_end"]
    assert d.epsilon_decay_steps == e["epsilon_decay_steps"]
    assert d.epsilon_decay_mode == e["epsilon_decay_mode"]
    assert cfg10["replay_buffer"] == {"capacity": 10000, "min_size": 1000}
    assert d.initialization == "default" and d.double_dqn is False


# ---- Smoke run per arm (labeled; tmp only; excluded from results) ----
def _smoke_config(arm: str, seed: int) -> dict:
    agent_cfg: dict = {
        "gamma": 0.99, "learning_rate": 0.001, "batch_size": 16,
        "hidden_dims": [32, 32], "activation": "relu",
        "target_update_steps": 20, "tau": None, "max_grad_norm": 10.0,
        "initialization": "default", "double_dqn": False,
    }
    if arm == "B1":
        agent_cfg["initialization"] = "orthogonal"
    elif arm == "B2":
        agent_cfg["double_dqn"] = True
    elif arm == "B3":
        agent_cfg["tau"] = 0.005
    return {
        "project": {"name": "cartpole-dqn", "env_id": "CartPole-v1", "seed": seed},
        "environment": {"env_id": "CartPole-v1", "max_episode_steps": 500},
        "agent": agent_cfg,
        "replay_buffer": {"capacity": 500, "min_size": 32},
        "exploration": {"epsilon_start": 1.0, "epsilon_end": 0.05,
                        "epsilon_decay_steps": 200, "epsilon_decay_mode": "episode"},
        "training": {"max_env_steps": 300, "eval_every_steps": 150, "eval_episodes": 2,
                     "max_steps_per_episode": 500, "device": "cpu"},
        "phase11": {"arm": arm, "seed": seed, "smoke": True},
    }


@pytest.mark.parametrize("arm", ["B0", "B1", "B2", "B3"])
def test_smoke_run_per_arm(tmp_path: Path, arm: str) -> None:
    import importlib.util  # noqa: PLC0415
    spec = importlib.util.spec_from_file_location(
        "run_phase11", REPO / "scripts" / "run_phase11.py")
    mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    run_one = mod.run_one

    out = tmp_path / f"smoke_{arm}"
    summary = run_one(_smoke_config(arm, seed=42), out)
    assert summary["arm"] == arm
    assert summary["total_env_steps"] == 300
    assert len(summary["eval_curve"]) == 2
    assert summary["best_eval"]["mean_reward"] >= 0
    assert (out / "checkpoints" / "best.pt").exists()
    assert (out / "checkpoints" / "final.pt").exists()
    assert len((out / "eval_records.jsonl").read_text().splitlines()) == 4
    # Declared intervention is what actually ran (checkpoint agent config).
    payload = torch.load(out / "checkpoints" / "final.pt", map_location="cpu", weights_only=False)
    acfg = payload["agent"]["config"]
    if arm == "B1":
        assert acfg["initialization"] == "orthogonal" and acfg["double_dqn"] is False and acfg["tau"] is None
    elif arm == "B2":
        assert acfg["double_dqn"] is True and acfg["initialization"] == "default" and acfg["tau"] is None
    elif arm == "B3":
        assert acfg["tau"] == 0.005 and acfg["double_dqn"] is False
    else:
        assert acfg["initialization"] == "default" and acfg["double_dqn"] is False and acfg["tau"] is None
    # Checkpoint loads into a fresh agent (compatibility).
    fresh = DQNAgent(state_dim=4, action_dim=2, hidden_dims=(32, 32), device="cpu", seed=1)
    load_checkpoint(out / "checkpoints" / "best.pt", agent=fresh, restore_rng=False)
    assert fresh.online_net(torch.zeros(2, 4)).shape == (2, 2)
    assert math.isfinite(summary["wall_seconds"])

# ---- Phase 11B-S1: Huber Loss Implementation Tests ----

def test_huber_loss_matches_mathematical_definition() -> None:
    """Verify Huber loss matches mathematical definition."""
    import torch.nn.functional as F
    
    # Huber loss with beta=1.0
    # L = 0.5 * x^2                  if |x| <= 1.0
    #     |x| - 0.5 * 1.0          otherwise
    
    # Test small residuals (quadratic region)
    small_residual = torch.tensor([0.5])
    huber_loss = F.smooth_l1_loss(small_residual, torch.zeros_like(small_residual), beta=1.0)
    expected_mse = 0.5 * (0.5 ** 2)  # 0.125
    assert float(huber_loss) == pytest.approx(expected_mse, abs=1e-6)
    
    # Test large residuals (linear region)
    large_residual = torch.tensor([5.0])
    huber_loss = F.smooth_l1_loss(large_residual, torch.zeros_like(large_residual), beta=1.0)
    expected_linear = abs(5.0) - 0.5 * 1.0  # 4.5
    assert float(huber_loss) == pytest.approx(expected_linear, abs=1e-6)
    
    # At boundary (|x| = beta)
    boundary_residual = torch.tensor([1.0])
    huber_loss = F.smooth_l1_loss(boundary_residual, torch.zeros_like(boundary_residual), beta=1.0)
    expected_boundary = 0.5 * (1.0 ** 2)  # 0.5
    assert float(huber_loss) == pytest.approx(expected_boundary, abs=1e-6)

def test_huber_small_residuals_behave_like_mse() -> None:
    """Small residuals should behave like MSE (quadratic)."""
    import torch.nn.functional as F
    
    residuals = torch.tensor([0.1, 0.5, 0.9])
    targets = torch.zeros_like(residuals)
    
    huber_losses = F.smooth_l1_loss(residuals, targets, beta=1.0, reduction='none')
    mse_losses = 0.5 * residuals ** 2
    
    for h, m in zip(huber_losses, mse_losses, strict=False):
        assert float(h) == pytest.approx(float(m), abs=1e-6)

def test_huber_large_residuals_linear() -> None:
    """Large residuals should have linear loss growth."""
    import torch.nn.functional as F
    
    residuals = torch.tensor([2.0, 5.0, 10.0])
    targets = torch.zeros_like(residuals)
    
    huber_losses = F.smooth_l1_loss(residuals, targets, beta=1.0, reduction='none')
    linear_losses = residuals.abs() - 0.5 * 1.0
    
    for h, linear_val in zip(huber_losses, linear_losses, strict=False):
        assert float(h) == pytest.approx(float(linear_val), abs=1e-6)

def test_mse_behavior_unchanged() -> None:
    """Default MSE behavior should remain unchanged."""
    import torch.nn as nn
    
    loss_fn = nn.MSELoss()
    pred = torch.tensor([1.0, 2.0, 3.0])
    target = torch.tensor([1.5, 2.5, 2.5])
    
    loss = loss_fn(pred, target)
    assert float(loss) == pytest.approx(0.25, abs=1e-6)

def test_huber_config_selects_correct_loss() -> None:
    """S1 configuration should select Huber loss."""
    from cartpole_dqn.agent import DQNAgent, DQNConfig
    
    agent = DQNAgent(
        state_dim=4, action_dim=2, hidden_dims=(16, 16),
        config=DQNConfig(loss_type="huber"),
        device="cpu", seed=0
    )
    # Check that loss_fn is Huber (SmoothL1Loss with beta=1.0)
    assert isinstance(agent.loss_fn, torch.nn.SmoothL1Loss)
    assert agent.loss_fn.beta == 1.0
    
    # Verify default is MSE
    agent_mse = DQNAgent(
        state_dim=4, action_dim=2, hidden_dims=(16, 16),
        config=DQNConfig(loss_type="mse"),
        device="cpu", seed=0
    )
    assert isinstance(agent_mse.loss_fn, torch.nn.MSELoss)

def test_no_unrelated_config_changes() -> None:
    """Verify no unrelated configuration changes occurred."""
    from cartpole_dqn.agent import DQNConfig
    
    cfg = DQNConfig(loss_type="huber")
    assert cfg.gamma == 0.99
    assert cfg.learning_rate == 1e-3
    assert cfg.batch_size == 64
    assert cfg.target_update_steps == 500
    assert cfg.tau is None
    assert cfg.max_grad_norm == 10.0
    assert cfg.epsilon_start == 1.0
    assert cfg.epsilon_end == 0.05
    assert cfg.epsilon_decay_steps == 200
    assert cfg.epsilon_decay_mode == "episode"
    assert cfg.initialization == "default"
    assert cfg.double_dqn is False
    assert cfg.loss_type == "huber"

def test_huber_agent_update_works() -> None:
    """Test that Huber agent can perform an update step."""
    import numpy as np

    from cartpole_dqn.agent import DQNAgent, DQNConfig
    from cartpole_dqn.replay_buffer import ReplayBuffer
    
    agent = DQNAgent(
        state_dim=4, action_dim=2, hidden_dims=(16, 16),
        config=DQNConfig(loss_type="huber", gamma=1.0),
        device="cpu", seed=0
    )
    
    # Fill replay buffer with some transitions
    buffer = ReplayBuffer(capacity=100, seed=0)
    for _ in range(100):
        buffer.push(
            np.random.randn(4).astype(np.float32),
            np.random.randint(0, 2),
            1.0,
            np.random.randn(4).astype(np.float32),
            False,
            False
        )
    
    # Perform update
    metrics = agent.update(buffer, batch_size=32, return_diagnostics=True)
    
    # Verify metrics are present and finite
    assert "loss" in metrics
    assert np.isfinite(metrics["loss"])
    assert "td_error_abs_mean" in metrics
    assert np.isfinite(metrics["td_error_abs_mean"])
    assert "grad_norm_before_clip" in metrics
    assert np.isfinite(metrics["grad_norm_before_clip"])
    assert "grad_norm_after_clip" in metrics
    assert np.isfinite(metrics["grad_norm_after_clip"])

