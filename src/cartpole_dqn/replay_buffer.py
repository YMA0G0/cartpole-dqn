"""Experience replay buffer (Phase 2)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch


@dataclass
class TransitionBatch:
    states: torch.Tensor
    actions: torch.Tensor
    rewards: torch.Tensor
    next_states: torch.Tensor
    terminated: torch.Tensor
    truncated: torch.Tensor


class ReplayBuffer:
    """Fixed-capacity circular replay buffer.

    Stores (state, action, reward, next_state, terminated, truncated).
    `terminated` and `truncated` are stored separately to preserve the
    Gymnasium distinction (bootstrap mask must use terminated only).
    """

    def __init__(self, capacity: int, *, seed: int | None = None) -> None:
        if capacity <= 0:
            raise ValueError(f"capacity must be > 0, got {capacity}")
        self.capacity = int(capacity)
        self._rng = np.random.default_rng(seed)
        self._states: list[np.ndarray] | None = None
        self._next_states: list[np.ndarray] | None = None
        self._actions = np.zeros((self.capacity,), dtype=np.int64)
        self._rewards = np.zeros((self.capacity,), dtype=np.float32)
        self._terminated = np.zeros((self.capacity,), dtype=np.bool_)
        self._truncated = np.zeros((self.capacity,), dtype=np.bool_)
        self._size = 0
        self._pos = 0

    def __len__(self) -> int:
        return self._size

    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        terminated: bool,
        truncated: bool,
    ) -> None:
        s = np.asarray(state, dtype=np.float32).reshape(-1)
        ns = np.asarray(next_state, dtype=np.float32).reshape(-1)
        if self._states is None:
            self._states = [np.zeros_like(s) for _ in range(self.capacity)]
            self._next_states = [np.zeros_like(ns) for _ in range(self.capacity)]
        if s.shape != self._states[0].shape:
            raise ValueError(f"state shape mismatch: {s.shape} vs {self._states[0].shape}")
        if ns.shape != self._next_states[0].shape:
            raise ValueError(f"next_state shape mismatch: {ns.shape} vs {self._next_states[0].shape}")
        self._states[self._pos] = s.copy()
        self._next_states[self._pos] = ns.copy()
        self._actions[self._pos] = int(action)
        self._rewards[self._pos] = float(reward)
        self._terminated[self._pos] = bool(terminated)
        self._truncated[self._pos] = bool(truncated)
        self._pos = (self._pos + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def sample(self, batch_size: int, *, device: str | torch.device = "cpu") -> TransitionBatch:
        if batch_size <= 0:
            raise ValueError(f"batch_size must be > 0, got {batch_size}")
        if self._size < batch_size:
            raise ValueError(f"Cannot sample {batch_size} transitions from buffer of size {self._size}")
        idx = self._rng.choice(self._size, size=batch_size, replace=False)
        assert self._states is not None and self._next_states is not None
        states = np.stack([self._states[i] for i in idx], axis=0)
        next_states = np.stack([self._next_states[i] for i in idx], axis=0)
        dev = torch.device(device)
        return TransitionBatch(
            states=torch.as_tensor(states, dtype=torch.float32, device=dev),
            actions=torch.as_tensor(self._actions[idx], dtype=torch.int64, device=dev),
            rewards=torch.as_tensor(self._rewards[idx], dtype=torch.float32, device=dev),
            next_states=torch.as_tensor(next_states, dtype=torch.float32, device=dev),
            terminated=torch.as_tensor(self._terminated[idx], dtype=torch.bool, device=dev),
            truncated=torch.as_tensor(self._truncated[idx], dtype=torch.bool, device=dev),
        )

    def diagnostics_snapshot(self) -> dict[str, Any]:
        """Read-only buffer diagnostics. No sampling/RNG consumption."""
        if self._size == 0:
            return {
                "buffer_capacity": int(self.capacity),
                "buffer_size": 0,
                "buffer_occupancy_fraction": 0.0,
                "buffer_position": int(self._pos),
                "terminal_fraction": 0.0,
                "truncated_fraction": 0.0,
                "done_fraction": 0.0,
                "reward_mean": 0.0,
                "reward_std": 0.0,
                "transition_age_oldest_steps": 0,
                "transition_age_newest_steps": 0,
                "transition_age_mean_steps": 0.0,
            }
        rewards = self._rewards[: self._size]
        terminated = self._terminated[: self._size]
        truncated = self._truncated[: self._size]
        done = np.logical_or(terminated, truncated)
        # Logical age in insertions: newest inserted transition has age 0.
        # Linear (not wrapped): indices 0..size-1 are oldest..newest.
        # Wrapped: oldest is at _pos, newest at _pos-1 (mod capacity).
        ages = np.empty((self._size,), dtype=np.int64)
        if self._size < self.capacity:
            # oldest index 0 => age size-1, newest index size-1 => age 0
            ages[:] = np.arange(self._size - 1, -1, -1, dtype=np.int64)
        else:
            # physical index i has logical order k where k=0 oldest ... k=size-1 newest
            # newest physical = (pos - 1) % capacity
            # age(i) = (newest_physical - i) % capacity
            newest = (self._pos - 1) % self.capacity
            phys = np.arange(self._size, dtype=np.int64)
            ages[:] = (newest - phys) % self.capacity
        return {
            "buffer_capacity": int(self.capacity),
            "buffer_size": int(self._size),
            "buffer_occupancy_fraction": float(self._size / self.capacity),
            "buffer_position": int(self._pos),
            "terminal_fraction": float(np.mean(terminated)),
            "truncated_fraction": float(np.mean(truncated)),
            "done_fraction": float(np.mean(done)),
            "reward_mean": float(np.mean(rewards)),
            "reward_std": float(np.std(rewards)),
            "transition_age_oldest_steps": int(np.max(ages)),
            "transition_age_newest_steps": int(np.min(ages)),
            "transition_age_mean_steps": float(np.mean(ages)),
        }

    def state_dict(self) -> dict[str, Any]:
        """Serializable buffer state for checkpointing."""
        return {
            "capacity": self.capacity,
            "size": self._size,
            "pos": self._pos,
            "rng_state": self._rng.bit_generator.state,
            "states": None if self._states is None else np.stack(self._states[: self._size], axis=0),
            "next_states": None if self._next_states is None else np.stack(self._next_states[: self._size], axis=0),
            "actions": self._actions[: self._size].copy(),
            "rewards": self._rewards[: self._size].copy(),
            "terminated": self._terminated[: self._size].copy(),
            "truncated": self._truncated[: self._size].copy(),
            # full arrays not needed beyond size when restoring in order; we restore linearly
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore buffer from state_dict()."""
        if int(state["capacity"]) != self.capacity:
            raise ValueError(f"Capacity mismatch: buffer={self.capacity} checkpoint={state['capacity']}")
        self._size = int(state["size"])
        self._pos = int(state["pos"])
        self._rng.bit_generator.state = state["rng_state"]
        # reset storage
        self._states = None
        self._next_states = None
        self._actions = np.zeros((self.capacity,), dtype=np.int64)
        self._rewards = np.zeros((self.capacity,), dtype=np.float32)
        self._terminated = np.zeros((self.capacity,), dtype=np.bool_)
        self._truncated = np.zeros((self.capacity,), dtype=np.bool_)
        states = state["states"]
        next_states = state["next_states"]
        if self._size == 0:
            return
        if states is None or next_states is None:
            raise ValueError("Checkpoint buffer has size>0 but missing states")
        states = np.asarray(states, dtype=np.float32)
        next_states = np.asarray(next_states, dtype=np.float32)
        self._states = [np.zeros(states.shape[1], dtype=np.float32) for _ in range(self.capacity)]
        self._next_states = [np.zeros(next_states.shape[1], dtype=np.float32) for _ in range(self.capacity)]
        for i in range(self._size):
            self._states[i] = states[i].copy()
            self._next_states[i] = next_states[i].copy()
        self._actions[: self._size] = np.asarray(state["actions"], dtype=np.int64)
        self._rewards[: self._size] = np.asarray(state["rewards"], dtype=np.float32)
        self._terminated[: self._size] = np.asarray(state["terminated"], dtype=np.bool_)
        self._truncated[: self._size] = np.asarray(state["truncated"], dtype=np.bool_)
