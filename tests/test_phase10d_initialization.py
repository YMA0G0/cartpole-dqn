"""Phase 10D-B tests: orthogonal initialization option (isolated treatment).

Covers spec items 1-12; item 13 (full existing suite) is run separately.
Default path must remain bit-identical to raw PyTorch nn.Linear construction.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch
from torch import nn

from cartpole_dqn.agent import DQNAgent, DQNConfig
from cartpole_dqn.checkpoint import load_checkpoint
from cartpole_dqn.network import (
    PRESET_ARCHITECTURES,
    QNetwork,
    build_preset_network,
    build_q_network,
)
from cartpole_dqn.trainer import train_dqn

REPO = Path(__file__).resolve().parents[1]
PHASE10C_BEST = REPO / "experiments/raw/phase10/baseline_seed42/checkpoints/best.pt"


def _linears(net: QNetwork) -> list[nn.Linear]:
    return [m for m in net.net if isinstance(m, nn.Linear)]


def _assert_semi_orthogonal(w: torch.Tensor, gain: float) -> None:
    """out<=in: WW^T = gain^2 I_out; out>in: W^T W = gain^2 I_in."""
    out, inn = w.shape
    if out <= inn:
        gram = w @ w.T
        expected = (gain**2) * torch.eye(out)
    else:
        gram = w.T @ w
        expected = (gain**2) * torch.eye(inn)
    assert torch.allclose(gram.double(), expected.double(), atol=1e-5), (
        f"gram mismatch shape={tuple(w.shape)} gain={gain}\n{gram}\nvs\n{expected}"
    )


# 1. Default initialization remains backward-compatible (identical RNG/order)
def test_default_matches_raw_pytorch_linear_construction() -> None:
    torch.manual_seed(1234)
    net = QNetwork(state_dim=4, action_dim=2, hidden_dims=(128, 128))
    torch.manual_seed(1234)
    expected = nn.Sequential(
        nn.Linear(4, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 2)
    )
    for got, exp in zip(_linears(net), [m for m in expected if isinstance(m, nn.Linear)], strict=True):
        assert torch.equal(got.weight, exp.weight)
        assert torch.equal(got.bias, exp.bias)
    assert net.initialization == "default"


def test_default_is_explicit_equivalent_to_implicit() -> None:
    torch.manual_seed(7)
    a = QNetwork(4, 2, (32, 32))
    torch.manual_seed(7)
    b = QNetwork(4, 2, (32, 32), initialization="default")
    for pa, pb in zip(a.parameters(), b.parameters(), strict=True):
        assert torch.equal(pa, pb)


# 2. Finite parameters
def test_orthogonal_parameters_finite() -> None:
    torch.manual_seed(0)
    net = QNetwork(4, 2, (128, 128), initialization="orthogonal")
    assert all(torch.isfinite(p).all() for p in net.parameters())


# 3. Biases zero
def test_orthogonal_biases_zero() -> None:
    net = QNetwork(4, 2, (64, 64), initialization="orthogonal")
    for lin in _linears(net):
        assert lin.bias is not None
        assert torch.equal(lin.bias, torch.zeros_like(lin.bias))


# 4/5/6. Semi-orthogonality and correct gains (hidden sqrt(2), output 1.0)
def test_orthogonal_hidden_and_output_gains() -> None:
    torch.manual_seed(0)
    net = QNetwork(4, 2, (128, 128), initialization="orthogonal")
    linears = _linears(net)
    assert len(linears) == 3
    for lin in linears[:-1]:
        _assert_semi_orthogonal(lin.weight.detach(), gain=math.sqrt(2.0))
    _assert_semi_orthogonal(linears[-1].weight.detach(), gain=1.0)
    # Output gain is NOT sqrt(2): row norms squared are 1, not 2.
    w_out = linears[-1].weight.detach()
    assert torch.allclose((w_out @ w_out.T).diagonal(), torch.ones(2), atol=1e-5)


def test_orthogonal_rectangular_presets() -> None:
    for name, hidden in [("deep", (256, 128, 64)), ("wide", (512,))]:
        torch.manual_seed(1)
        net = build_preset_network(name, state_dim=4, action_dim=2, initialization="orthogonal")
        linears = _linears(net)
        for lin in linears[:-1]:
            _assert_semi_orthogonal(lin.weight.detach(), gain=math.sqrt(2.0))
        _assert_semi_orthogonal(linears[-1].weight.detach(), gain=1.0)
        assert net.hidden_dims == hidden


# 7. Same seed reproducible
def test_orthogonal_same_seed_reproducible() -> None:
    torch.manual_seed(99)
    a = QNetwork(4, 2, (128, 128), initialization="orthogonal")
    torch.manual_seed(99)
    b = QNetwork(4, 2, (128, 128), initialization="orthogonal")
    for pa, pb in zip(a.parameters(), b.parameters(), strict=True):
        assert torch.equal(pa, pb)


# 8. Different seeds differ
def test_orthogonal_different_seeds_differ() -> None:
    torch.manual_seed(1)
    a = QNetwork(4, 2, (128, 128), initialization="orthogonal")
    torch.manual_seed(2)
    b = QNetwork(4, 2, (128, 128), initialization="orthogonal")
    assert any(not torch.equal(pa, pb) for pa, pb in zip(a.parameters(), b.parameters(), strict=True))


# 9. Forward shape unchanged
def test_orthogonal_forward_shape() -> None:
    net = QNetwork(4, 2, (128, 128), initialization="orthogonal")
    assert net(torch.randn(16, 4)).shape == (16, 2)
    assert net(torch.randn(4)).shape == (1, 2)


# 10. Parameter count unchanged
def test_orthogonal_parameter_count_unchanged() -> None:
    assert QNetwork(4, 2, (128, 128)).num_parameters == 17410
    assert QNetwork(4, 2, (128, 128), initialization="orthogonal").num_parameters == 17410


# 11. Existing checkpoints still load (default and orthogonal agents)
def test_existing_phase10c_checkpoint_loads() -> None:
    if not PHASE10C_BEST.exists():
        pytest.skip("local Phase 10C checkpoint not published (see README: Checkpoint policy)")
    payload = torch.load(PHASE10C_BEST, map_location="cpu", weights_only=False)
    expected_online = payload["agent"]["online_net"]
    for init in ["default", "orthogonal"]:
        agent = DQNAgent(
            state_dim=4, action_dim=2, hidden_dims=(128, 128),
            config=DQNConfig(initialization=init), device="cpu", seed=0,
        )
        load_checkpoint(PHASE10C_BEST, agent=agent, restore_rng=False)
        for key, tensor in expected_online.items():
            assert torch.equal(agent.online_net.state_dict()[key], tensor)
        assert agent.online_net(torch.randn(2, 4)).shape == (2, 2)


# 12. Presets unchanged (architecture dims and counts, both schemes)
def test_presets_unchanged() -> None:
    assert PRESET_ARCHITECTURES["shallow"].hidden_dims == (128, 128)
    assert PRESET_ARCHITECTURES["deep"].hidden_dims == (256, 128, 64)
    assert PRESET_ARCHITECTURES["wide"].hidden_dims == (512,)
    expected_counts = {"shallow": 17410, "deep": 42562, "wide": 3586}
    for name, count in expected_counts.items():
        for init in ["default", "orthogonal"]:
            net = build_preset_network(name, state_dim=4, action_dim=2, initialization=init)
            assert net.num_parameters == count
            assert net.initialization == init


def test_invalid_initialization_raises() -> None:
    with pytest.raises(ValueError, match="Unsupported initialization"):
        QNetwork(4, 2, (32,), initialization="xavier")
    with pytest.raises(ValueError):
        build_q_network(state_dim=4, action_dim=2, hidden_dims=(32,), initialization="kaiming")


def test_forward_consumes_no_rng() -> None:
    torch.manual_seed(5)
    net = QNetwork(4, 2, (32, 32), initialization="orthogonal")
    x = torch.zeros(3, 4)
    state_before = torch.get_rng_state()
    with torch.no_grad():
        _ = net(x)
        _ = net(x)
    assert torch.equal(state_before, torch.get_rng_state())


def test_agent_wiring_and_checkpoint_metadata(tmp_path: Path) -> None:
    agent = DQNAgent(
        state_dim=4, action_dim=2, hidden_dims=(128, 128),
        config=DQNConfig(initialization="orthogonal"), device="cpu", seed=42,
    )
    assert agent.online_net.initialization == "orthogonal"
    assert all(torch.equal(lin.bias, torch.zeros_like(lin.bias)) for lin in _linears(agent.online_net))
    # target synced from online at construction
    for po, pt in zip(agent.online_net.parameters(), agent.target_net.parameters(), strict=True):
        assert torch.equal(po, pt)
    sd = agent.state_dict()
    assert sd["initialization"] == "orthogonal"
    assert sd["config"]["initialization"] == "orthogonal"
    default_agent = DQNAgent(state_dim=4, action_dim=2, hidden_dims=(8,), device="cpu", seed=0)
    assert default_agent.state_dict()["initialization"] == "default"
    assert default_agent.state_dict()["config"]["initialization"] == "default"


def test_trainer_passes_initialization_from_config(tmp_path: Path) -> None:
    cfg = {
        "project": {"name": "cartpole-dqn", "env_id": "CartPole-v1", "seed": 42},
        "environment": {"env_id": "CartPole-v1", "max_episode_steps": 500},
        "agent": {
            "gamma": 0.99, "learning_rate": 0.001, "batch_size": 16,
            "hidden_dims": [32, 32], "activation": "relu",
            "target_update_steps": 20, "tau": None, "max_grad_norm": 10.0,
            "initialization": "orthogonal",
        },
        "replay_buffer": {"capacity": 500, "min_size": 32},
        "exploration": {"epsilon_start": 1.0, "epsilon_end": 0.05,
                        "epsilon_decay_steps": 20, "epsilon_decay_mode": "episode"},
        "training": {
            "num_episodes": 4, "max_steps_per_episode": 100,
            "eval_every_episodes": 4, "eval_episodes": 2,
            "save_every_episodes": 4, "log_every_episodes": 1000,
            "device": "cpu",
            "checkpoint_dir": str(tmp_path / "checkpoints"),
            "results_dir": str(tmp_path / "results"),
        },
        "evaluation": {"episodes": 2, "epsilon": 0.0},
    }
    train_dqn(cfg)
    payload = torch.load(tmp_path / "checkpoints/episode_00004.pt", map_location="cpu", weights_only=False)
    assert payload["agent"]["config"]["initialization"] == "orthogonal"
    assert payload["agent"]["initialization"] == "orthogonal"
    # config_used.yaml records the scheme in the agent block
    assert "initialization: orthogonal" in (tmp_path / "results/config_used.yaml").read_text()
