"""Checkpoint save/load (Phase 5)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from cartpole_dqn.agent import DQNAgent
from cartpole_dqn.replay_buffer import ReplayBuffer
from cartpole_dqn.utils import ensure_dir, env_metadata, save_json, utc_now_iso


def _rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python_random": __import__("random").getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda_all"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_state(state: dict[str, Any]) -> None:
    __import__("random").setstate(state["python_random"])
    np.random.set_state(state["numpy"])
    torch_rng = state["torch"]
    if isinstance(torch_rng, torch.Tensor):
        torch.set_rng_state(torch_rng)
    else:
        torch.set_rng_state(torch.as_tensor(torch_rng, dtype=torch.uint8))
    if torch.cuda.is_available() and "torch_cuda_all" in state:
        cuda_states = state["torch_cuda_all"]
        torch.cuda.set_rng_state_all(cuda_states)


def save_checkpoint(
    path: str | Path,
    *,
    agent: DQNAgent,
    replay_buffer: ReplayBuffer | None = None,
    episode: int,
    global_step: int,
    epsilon: float,
    config: dict[str, Any],
    training_history: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Save full training checkpoint (model+optimizer+buffer+rng+metadata)."""
    p = Path(path)
    ensure_dir(p.parent)
    payload: dict[str, Any] = {
        "format_version": 1,
        "saved_at_utc": utc_now_iso(),
        "episode": int(episode),
        "global_step": int(global_step),
        "epsilon": float(epsilon),
        "config": config,
        "agent": agent.state_dict(),
        "replay_buffer": replay_buffer.state_dict() if replay_buffer is not None else None,
        "training_history": training_history or {},
        "rng_state": _rng_state(),
        "metadata": env_metadata(),
        "extra": extra or {},
    }
    torch.save(payload, p)
    # sidecar metadata for quick inspection (no tensors)
    meta = {k: v for k, v in payload.items() if k not in {"agent", "replay_buffer", "rng_state", "training_history"}}
    meta["has_replay_buffer"] = payload["replay_buffer"] is not None
    meta["training_history_keys"] = list((training_history or {}).keys())
    save_json(meta, p.with_suffix(p.suffix + ".meta.json"))
    return p


def load_checkpoint(
    path: str | Path,
    *,
    agent: DQNAgent,
    replay_buffer: ReplayBuffer | None = None,
    map_location: str | torch.device = "cpu",
    restore_rng: bool = True,
    strict_config: bool = False,
    expected_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Load checkpoint into agent/buffer. Returns full payload."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Checkpoint not found: {p}")
    payload = torch.load(p, map_location=map_location, weights_only=False)
    if not isinstance(payload, dict) or "agent" not in payload:
        raise ValueError(f"Invalid checkpoint format: {p}")

    if strict_config and expected_config is not None:
        # minimal compatibility check
        for key in ("env_id", "state_dim", "action_dim"):
            if key in expected_config and key in payload.get("config", {}):
                if expected_config[key] != payload["config"][key]:
                    raise ValueError(f"Config mismatch for {key}: {expected_config[key]} != {payload['config'][key]}")

    agent.load_state_dict(payload["agent"])
    if replay_buffer is not None and payload.get("replay_buffer") is not None:
        replay_buffer.load_state_dict(payload["replay_buffer"])
    if restore_rng and "rng_state" in payload:
        try:
            _restore_rng_state(payload["rng_state"])
        except Exception as e:
            # RNG restore can fail across platforms/torch versions; do not crash loading.
            payload["_rng_restore_warning"] = str(e)
    return payload
