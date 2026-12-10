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
