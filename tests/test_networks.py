"""Phase 2 tests: Q-network and presets."""

from __future__ import annotations

import pytest
import torch

from cartpole_dqn.network import (
    PRESET_ARCHITECTURES,
    QNetwork,
    build_preset_network,
    build_q_network,
)


def test_qnetwork_forward_shape_batch() -> None:
    net = QNetwork(state_dim=4, action_dim=2, hidden_dims=(128, 128))
    x = torch.randn(16, 4)
    y = net(x)
    assert y.shape == (16, 2)
    assert torch.isfinite(y).all()


def test_qnetwork_forward_shape_single() -> None:
    net = QNetwork(state_dim=4, action_dim=2, hidden_dims=(64, 64))
    x = torch.randn(4)
    y = net(x)
    assert y.shape == (1, 2)


def test_qnetwork_parameter_count_deterministic() -> None:
    net = QNetwork(state_dim=4, action_dim=2, hidden_dims=(128, 128))
    # (4*128+128) + (128*128+128) + (128*2+2) = 640 + 16512 + 258 = 17410
    assert net.num_parameters == 17410


def test_preset_architectures_exist() -> None:
    assert set(PRESET_ARCHITECTURES.keys()) == {"shallow", "deep", "wide"}


def test_build_preset_shallow() -> None:
    net = build_preset_network("shallow", state_dim=4, action_dim=2)
    assert net.hidden_dims == (128, 128)
    assert net(torch.randn(2, 4)).shape == (2, 2)


def test_build_preset_deep() -> None:
    net = build_preset_network("deep", state_dim=4, action_dim=2)
    assert net.hidden_dims == (256, 128, 64)
    assert net(torch.randn(2, 4)).shape == (2, 2)


def test_build_preset_wide() -> None:
    net = build_preset_network("wide", state_dim=4, action_dim=2)
    assert net.hidden_dims == (512,)
    assert net(torch.randn(2, 4)).shape == (2, 2)


def test_architecture_parameter_counts_differ() -> None:
    shallow = build_preset_network("shallow", state_dim=4, action_dim=2).num_parameters
    deep = build_preset_network("deep", state_dim=4, action_dim=2).num_parameters
    wide = build_preset_network("wide", state_dim=4, action_dim=2).num_parameters
    # All three presets must be distinct architectures with different parameter counts.
    assert len({shallow, deep, wide}) == 3
    # Expected counts for (state_dim=4, action_dim=2):
    # shallow [128,128]: (4*128+128) + (128*128+128) + (128*2+2) = 17410
    # deep    [256,128,64]: (4*256+256) + (256*128+128) + (128*64+64) + (64*2+2) = 42562
    # wide    [512]: (4*512+512) + (512*2+2) = 3586
    assert shallow == 17410
    assert deep == 42562
    assert wide == 3586


def test_build_q_network_custom() -> None:
    net = build_q_network(state_dim=4, action_dim=2, hidden_dims=[32, 16], activation="relu")
    y = net(torch.randn(3, 4))
    assert y.shape == (3, 2)


def test_invalid_hidden_dims() -> None:
    with pytest.raises(ValueError):
        QNetwork(state_dim=4, action_dim=2, hidden_dims=[])


def test_invalid_state_action_dims() -> None:
    with pytest.raises(ValueError):
        QNetwork(state_dim=0, action_dim=2, hidden_dims=[8])
    with pytest.raises(ValueError):
        QNetwork(state_dim=4, action_dim=0, hidden_dims=[8])


def test_wrong_input_dim_raises() -> None:
    net = QNetwork(state_dim=4, action_dim=2, hidden_dims=(8,))
    with pytest.raises(ValueError):
        net(torch.randn(2, 5))


def test_unknown_preset_raises() -> None:
    with pytest.raises(KeyError):
        build_preset_network("tiny", state_dim=4, action_dim=2)


def test_network_is_deterministic_in_eval() -> None:
    net = QNetwork(state_dim=4, action_dim=2, hidden_dims=(32, 32))
    net.eval()
    x = torch.randn(1, 4)
    with torch.no_grad():
        y1 = net(x)
        y2 = net(x)
    assert torch.equal(y1, y2)
