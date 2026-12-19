"""DQN agent: action selection + Bellman update (Phases 2-3)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import nn

from cartpole_dqn.network import QNetwork
from cartpole_dqn.replay_buffer import ReplayBuffer


def _tensor_stats_1d(x: torch.Tensor) -> dict[str, float]:
    """Compute basic stats for a 1D float tensor. Read-only; no RNG use."""
    if x.ndim != 1:
        x = x.reshape(-1)
    if x.numel() == 0:
        nan = float("nan")
        return {"mean": nan, "std": nan, "min": nan, "max": nan}
    x_detached = x.detach()
    return {
        "mean": float(x_detached.mean().item()),
        "std": float(x_detached.std(unbiased=False).item()),
        "min": float(x_detached.min().item()),
        "max": float(x_detached.max().item()),
    }


def _grad_total_norm(parameters: list[torch.nn.Parameter], *, norm_type: float = 2.0) -> tuple[float, bool]:
    """Total grad norm (same formula as clip_grad_norm_) and non-finite detection."""
    grads = [p.grad.detach() for p in parameters if p.grad is not None]
    if not grads:
        return 0.0, False
    has_nonfinite = any(not torch.isfinite(g).all().item() for g in grads)
    if has_nonfinite:
        return float("inf"), True
    device = grads[0].device
    if norm_type == float("inf"):
        total = max(g.detach().abs().max().to(device) for g in grads)
        return float(total.item()), False
    total_norm = torch.norm(torch.stack([torch.norm(g.detach(), norm_type).to(device) for g in grads]), norm_type)
    return float(total_norm.item()), False


def compute_parameter_l2_distance(model_a: nn.Module, model_b: nn.Module) -> float:
    """Read-only L2 distance between parameter vectors of two same-shaped models."""
    total = 0.0
    for pa, pb in zip(model_a.parameters(), model_b.parameters(), strict=True):
        diff = pa.detach() - pb.detach()
        total += float((diff * diff).sum().item())
    return float(total ** 0.5)


@dataclass
class DQNConfig:
    gamma: float = 0.99
    learning_rate: float = 1e-3
    batch_size: int = 64
    target_update_steps: int = 500  # hard update interval in env steps
    tau: float | None = None  # if set, use soft update: theta- <- tau*theta + (1-tau)*theta-
    max_grad_norm: float = 10.0
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_steps: int = 200  # per assignment formula denominator (episode-based by default)
    epsilon_decay_mode: str = "episode"  # "episode" or "step"
    # Phase 10D-B: "default" preserves original PyTorch Linear init exactly;
    # "orthogonal" is the isolated treatment (see network.QNetwork).
    initialization: str = "default"
    # Phase 11 B2: False = original max-target DQN (default, unchanged);
    # True = Double DQN (online argmax selects, target evaluates).
    double_dqn: bool = False
    # Phase 11B-S1: "mse" (default) or "huber" with beta=1.0
    loss_type: str = "mse"


class DQNAgent:
    def __init__(
        self,
        *,
        state_dim: int,
        action_dim: int,
        hidden_dims: tuple[int, ...] | list[int] = (128, 128),
        config: DQNConfig | None = None,
        device: str | torch.device = "cpu",
        seed: int | None = None,
    ) -> None:
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.config = config or DQNConfig()
        self.device = torch.device(device)
        self._rng = np.random.default_rng(seed)

        self.online_net = QNetwork(
            state_dim, action_dim, hidden_dims, initialization=self.config.initialization
        ).to(self.device)
        self.target_net = QNetwork(
            state_dim, action_dim, hidden_dims, initialization=self.config.initialization
        ).to(self.device)
        self.target_net.load_state_dict(self.online_net.state_dict())
        self.target_net.eval()
        for p in self.target_net.parameters():
            p.requires_grad_(False)

        self.optimizer = torch.optim.Adam(self.online_net.parameters(), lr=self.config.learning_rate)
        # Phase 11B-S1: loss function selection (MSE or Huber with beta=1.0)
        if self.config.loss_type == "huber":
            self.loss_fn = nn.SmoothL1Loss(beta=1.0)
        else:
            self.loss_fn = nn.MSELoss()
        self.total_env_steps = 0
        self.total_updates = 0

    def select_action(self, state: np.ndarray, *, epsilon: float, greedy: bool = False) -> int:
        """Epsilon-greedy action selection. No gradients."""
        if not greedy and self._rng.random() < float(epsilon):
            return int(self._rng.integers(0, self.action_dim))
        state_t = torch.as_tensor(np.asarray(state, dtype=np.float32), device=self.device).unsqueeze(0)
        with torch.no_grad():
            q_values = self.online_net(state_t)
        return int(torch.argmax(q_values, dim=1).item())

    def compute_epsilon(self, *, episode: int, env_step: int) -> float:
        cfg = self.config
        t = episode if cfg.epsilon_decay_mode == "episode" else env_step
        # Assignment formula: epsilon_t = epsilon_min + (epsilon_0 - epsilon_min) * exp(-t/200)
        # We keep denominator configurable as epsilon_decay_steps (default 200).
        eps = cfg.epsilon_end + (cfg.epsilon_start - cfg.epsilon_end) * np.exp(-float(t) / float(cfg.epsilon_decay_steps))
        return float(max(cfg.epsilon_end, min(cfg.epsilon_start, eps)))

    def compute_td_targets(
        self,
        rewards: torch.Tensor,
        next_states: torch.Tensor,
        terminated: torch.Tensor,
        *,
        gamma: float | None = None,
        return_diagnostics: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, float]]:
        """Bellman target: r + gamma * Q_target(s', a*) * (1 - terminated).

        Standard DQN (default): a* = argmax_a' Q_target(s',a') (max).
        Double DQN (config.double_dqn=True, Phase 11 B2): a* = argmax_a' Q_online(s',a'),
        evaluated with Q_target(s',a*). Selection/evaluation nets are only forwarded (no_grad).
        Diagnostic keys next_q_max_* describe the bootstrapped target-Q values used
        (max under standard DQN; online-selected under Double DQN).

        IMPORTANT: bootstrap mask uses `terminated` ONLY (not truncated).
        """
        g = self.config.gamma if gamma is None else float(gamma)
        with torch.no_grad():
            next_q = self.target_net(next_states)  # (B, A)
            if self.config.double_dqn:
                online_next_q = self.online_net(next_states)  # (B, A)
                best_actions = online_next_q.argmax(dim=1, keepdim=True)  # (B, 1)
                max_next_q = next_q.gather(1, best_actions).squeeze(1)  # (B,)
            else:
                max_next_q = next_q.max(dim=1).values  # (B,)
            not_terminated = (~terminated.bool()).float()
            targets = rewards.float() + g * max_next_q * not_terminated
        if not return_diagnostics:
            return targets
        diag = {
            "next_q_max_mean": float(max_next_q.mean().item()),
            "next_q_max_std": float(max_next_q.std(unbiased=False).item()),
            "next_q_max_min": float(max_next_q.min().item()),
            "next_q_max_max": float(max_next_q.max().item()),
        }
        return targets, diag

    def update(
        self,
        replay_buffer: ReplayBuffer,
        *,
        batch_size: int | None = None,
        return_diagnostics: bool = False,
    ) -> dict[str, float | int | bool]:
        """One gradient update from replay buffer. Returns metrics.

        Diagnostics are observational only: they reuse tensors already computed for
        the update and do not alter Bellman math, optimizer, RNG, or sampling.
        """
        bs = int(batch_size or self.config.batch_size)
        batch = replay_buffer.sample(bs, device=self.device)

        q_all = self.online_net(batch.states)  # (B, A)
        q_selected = q_all.gather(1, batch.actions.long().unsqueeze(1)).squeeze(1)  # (B,)

        target_result = self.compute_td_targets(
            batch.rewards,
            batch.next_states,
            batch.terminated,
            return_diagnostics=return_diagnostics,
        )
        if return_diagnostics:
            targets, target_diag = target_result  # type: ignore[misc]
        else:
            targets = target_result  # type: ignore[assignment]
            target_diag = {}
        loss = self.loss_fn(q_selected, targets)

        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        params = [p for p in self.online_net.parameters() if p.grad is not None]
        grad_norm_before_clip, grad_nonfinite = _grad_total_norm(params)
        # clip_grad_norm_ returns the pre-clip norm; compute actual post-clip norm separately (read-only).
        torch.nn.utils.clip_grad_norm_(self.online_net.parameters(), self.config.max_grad_norm)
        grad_norm_after_clip, grad_nonfinite_after = _grad_total_norm(params)
        grad_nonfinite = bool(grad_nonfinite or grad_nonfinite_after)
        self.optimizer.step()
        self.total_updates += 1

        with torch.no_grad():
            td_errors = (targets - q_selected).detach()
            td_abs = td_errors.abs()
            q_stats = _tensor_stats_1d(q_selected)
            target_stats = _tensor_stats_1d(targets.detach())
            td_stats = _tensor_stats_1d(td_errors)
            td_abs_mean = float(td_abs.mean().item())
            td_mse = float((td_errors * td_errors).mean().item())

        metrics: dict[str, float | int | bool] = {
            "loss": float(loss.item()),
            "q_mean": q_stats["mean"],
            "q_max": q_stats["max"],
            "target_mean": target_stats["mean"],
            "td_error_abs_mean": td_abs_mean,
            "grad_norm": grad_norm_before_clip,  # backward-compat: pre-clip norm
            "q_std": q_stats["std"],
            "q_min": q_stats["min"],
            "target_std": target_stats["std"],
            "target_min": target_stats["min"],
            "target_max": target_stats["max"],
            "td_error_mean": td_stats["mean"],
            "td_error_std": td_stats["std"],
            "td_error_min": td_stats["min"],
            "td_error_max": td_stats["max"],
            "td_error_mse": td_mse,
            "grad_norm_before_clip": grad_norm_before_clip,
            "grad_norm_after_clip": grad_norm_after_clip,
            "grad_clipped": bool(grad_norm_before_clip > float(self.config.max_grad_norm)),
            "grad_nonfinite": bool(grad_nonfinite),
            "batch_size": int(bs),
            "update_index": int(self.total_updates),
        }
        if return_diagnostics:
            metrics.update(target_diag)
        return metrics

    def maybe_update_target(
        self,
        *,
        env_step: int,
        return_diagnostics: bool = False,
    ) -> bool | dict[str, Any]:
        """Hard/soft target update based on configured strategy.

        Default return is bool for backward compatibility.
        When return_diagnostics=True, returns a dict (truthy on update, with updated=False when no update).
        """
        cfg = self.config
        if cfg.tau is not None:
            tau = float(cfg.tau)
            distance_before = compute_parameter_l2_distance(self.online_net, self.target_net) if return_diagnostics else None
            with torch.no_grad():
                for tp, op in zip(self.target_net.parameters(), self.online_net.parameters(), strict=True):
                    tp.data.mul_(1.0 - tau).add_(op.data, alpha=tau)
            if not return_diagnostics:
                return True
            distance_after = compute_parameter_l2_distance(self.online_net, self.target_net)
            return {
                "updated": True,
                "mode": "soft",
                "env_step": int(env_step),
                "tau": float(tau),
                "target_update_steps": int(cfg.target_update_steps),
                "online_target_param_l2_before": float(distance_before),
                "online_target_param_l2_after": float(distance_after),
            }
        if cfg.target_update_steps > 0 and env_step > 0 and env_step % cfg.target_update_steps == 0:
            distance_before = compute_parameter_l2_distance(self.online_net, self.target_net) if return_diagnostics else None
            self.sync_target_network()
            if not return_diagnostics:
                return True
            distance_after = compute_parameter_l2_distance(self.online_net, self.target_net)
            return {
                "updated": True,
                "mode": "hard",
                "env_step": int(env_step),
                "tau": None,
                "target_update_steps": int(cfg.target_update_steps),
                "online_target_param_l2_before": float(distance_before),
                "online_target_param_l2_after": float(distance_after),
            }
        if return_diagnostics:
            return {
                "updated": False,
                "mode": "soft" if cfg.tau is not None else "hard",
                "env_step": int(env_step),
                "tau": None if cfg.tau is None else float(cfg.tau),
                "target_update_steps": int(cfg.target_update_steps),
                "online_target_param_l2_before": None,
                "online_target_param_l2_after": None,
            }
        return False

    def sync_target_network(self) -> None:
        self.target_net.load_state_dict(self.online_net.state_dict())

    def online_target_param_l2_distance(self) -> float:
        """Read-only parameter-space distance between online and target networks."""
        return compute_parameter_l2_distance(self.online_net, self.target_net)

    def state_dict(self) -> dict[str, Any]:
        return {
            "online_net": self.online_net.state_dict(),
            "target_net": self.target_net.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "total_env_steps": self.total_env_steps,
            "total_updates": self.total_updates,
            "config": self.config.__dict__.copy(),
            "state_dim": self.state_dim,
            "action_dim": self.action_dim,
            "hidden_dims": list(self.online_net.hidden_dims),
            # Phase 10D-B: record scheme alongside config (additive; loaders ignore it).
            "initialization": self.online_net.initialization,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.online_net.load_state_dict(state["online_net"])
        self.target_net.load_state_dict(state["target_net"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.total_env_steps = int(state.get("total_env_steps", 0))
        self.total_updates = int(state.get("total_updates", 0))
