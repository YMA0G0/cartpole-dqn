"""Q-network definitions for CartPole DQN (Phase 2/3; Phase 10D-B init option)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn

INITIALIZATION_DEFAULT = "default"
INITIALIZATION_ORTHOGONAL = "orthogonal"
VALID_INITIALIZATIONS = (INITIALIZATION_DEFAULT, INITIALIZATION_ORTHOGONAL)


@dataclass(frozen=True)
class NetworkConfig:
    name: str
    hidden_dims: tuple[int, ...]
    activation: str = "relu"

    @property
    def num_hidden_layers(self) -> int:
        return len(self.hidden_dims)


# Assignment-required architecture presets
PRESET_ARCHITECTURES: dict[str, NetworkConfig] = {
    "shallow": NetworkConfig(name="shallow", hidden_dims=(128, 128)),
    "deep": NetworkConfig(name="deep", hidden_dims=(256, 128, 64)),
    "wide": NetworkConfig(name="wide", hidden_dims=(512,)),
}


def _make_activation(name: str) -> nn.Module:
    name = name.lower()
    if name == "relu":
        return nn.ReLU()
    if name == "tanh":
        return nn.Tanh()
    if name == "gelu":
        return nn.GELU()
    raise ValueError(f"Unsupported activation: {name!r}")


class QNetwork(nn.Module):
    """Configurable MLP mapping state -> Q-values for each action.

    ``initialization="default"`` (default) preserves the original PyTorch
    ``nn.Linear`` initialization exactly, including RNG consumption order.
    ``initialization="orthogonal"`` (Phase 10D-B treatment) applies, at
    construction time only: ``nn.init.orthogonal_`` with ``gain=sqrt(2)``
    to hidden Linear weights (ReLU; gain 1.0 for other activations),
    ``gain=1.0`` to the output Linear weight, and zero biases everywhere.
    No initialization occurs during forward passes or training.
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_dims: tuple[int, ...] | list[int] = (128, 128),
        *,
        activation: str = "relu",
        initialization: str = INITIALIZATION_DEFAULT,
    ) -> None:
        super().__init__()
        if state_dim <= 0 or action_dim <= 0:
            raise ValueError("state_dim and action_dim must be positive")
        if len(hidden_dims) == 0:
            raise ValueError("hidden_dims must not be empty")
        initialization = str(initialization).lower()
        if initialization not in VALID_INITIALIZATIONS:
            raise ValueError(
                f"Unsupported initialization: {initialization!r}. "
                f"Expected one of {VALID_INITIALIZATIONS}"
            )
        dims = [int(state_dim), *[int(h) for h in hidden_dims], int(action_dim)]
        layers: list[nn.Module] = []
        for i in range(len(dims) - 2):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            layers.append(_make_activation(activation))
        layers.append(nn.Linear(dims[-2], dims[-1]))
        self.net = nn.Sequential(*layers)
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.hidden_dims = tuple(int(h) for h in hidden_dims)
        self.initialization = initialization
        if initialization == INITIALIZATION_ORTHOGONAL:
            self._apply_orthogonal_initialization(activation)

    def _apply_orthogonal_initialization(self, activation: str) -> None:
        """Construction-time only; consumes RNG once per Linear weight."""
        linears = [m for m in self.net if isinstance(m, nn.Linear)]
        hidden_gain = math.sqrt(2.0) if str(activation).lower() == "relu" else 1.0
        for i, linear in enumerate(linears):
            gain = hidden_gain if i < len(linears) - 1 else 1.0
            nn.init.orthogonal_(linear.weight, gain=gain)
            if linear.bias is not None:
                nn.init.zeros_(linear.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 1:
            x = x.unsqueeze(0)
        if x.shape[-1] != self.state_dim:
            raise ValueError(f"Expected input last dim {self.state_dim}, got {x.shape[-1]}")
        return self.net(x.float())

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


def build_q_network(
    *,
    state_dim: int,
    action_dim: int,
    hidden_dims: tuple[int, ...] | list[int] = (128, 128),
    activation: str = "relu",
    initialization: str = INITIALIZATION_DEFAULT,
) -> QNetwork:
    return QNetwork(
        state_dim=state_dim,
        action_dim=action_dim,
        hidden_dims=hidden_dims,
        activation=activation,
        initialization=initialization,
    )


def build_preset_network(
    name: str,
    *,
    state_dim: int,
    action_dim: int,
    initialization: str = INITIALIZATION_DEFAULT,
) -> QNetwork:
    key = name.lower()
    if key not in PRESET_ARCHITECTURES:
        raise KeyError(f"Unknown preset {name!r}. Available: {sorted(PRESET_ARCHITECTURES)}")
    cfg = PRESET_ARCHITECTURES[key]
    return build_q_network(
        state_dim=state_dim,
        action_dim=action_dim,
        hidden_dims=cfg.hidden_dims,
        activation=cfg.activation,
        initialization=initialization,
    )
