"""Export a stripped, inference-only checkpoint from a full training checkpoint.

The public repository publishes ONE checkpoint: the Phase 11 B0 final-policy
weights exported from
``experiments/raw/phase11/runs/B0_seed42/checkpoints/final.pt`` by removing
optimizer state, replay buffer and RNG state (full training checkpoint,
~0.9 MB with optimizer+buffer, is not published). The exported file keeps
the payload layout that ``cartpole_dqn.checkpoint.load_checkpoint`` expects
(``agent`` state dict with online/target weights and a *fresh empty*
optimizer), so existing evaluation utilities load it unchanged.

Usage:
    python scripts/export_inference_checkpoint.py \
        --source experiments/raw/phase11/runs/B0_seed42/checkpoints/final.pt \
        --out checkpoints/cartpole_dqn_b0_final_inference.pt
"""

from __future__ import annotations

import argparse
import copy
import hashlib
from pathlib import Path

import torch

from cartpole_dqn.agent import DQNAgent
from cartpole_dqn.utils import env_metadata, utc_now_iso


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    src_hash = sha256(args.source)
    payload = torch.load(args.source, map_location="cpu", weights_only=False)
    agent_state = payload["agent"]
    hidden_dims = tuple(int(x) for x in agent_state["hidden_dims"])

    agent = DQNAgent(
        state_dim=int(agent_state["state_dim"]), action_dim=int(agent_state["action_dim"]),
        hidden_dims=hidden_dims, device="cpu", seed=0)
    agent.online_net.load_state_dict(copy.deepcopy(agent_state["online_net"]))
    agent.target_net.load_state_dict(copy.deepcopy(agent_state["online_net"]))
    agent.total_env_steps = int(agent_state.get("total_env_steps", payload.get("global_step", 0)))
    agent.total_updates = int(agent_state.get("total_updates", 0))

    exported = {
        "format_version": 2,
        "inference_only": True,
        "label": "Phase 11 - B0 - Final Checkpoint (inference export)",
        "saved_at_utc": utc_now_iso(),
        "episode": int(payload["episode"]),
        "global_step": int(payload["global_step"]),
        "epsilon": float(payload["epsilon"]),
        "config": payload["config"],
        "agent": agent.state_dict(),
        "replay_buffer": None,
        "training_history": {},
        "metadata": env_metadata(),
        "extra": {
            "source_checkpoint_sha256": src_hash,
            "source_artifact": "experiments/raw/phase11/runs/B0_seed42/checkpoints/final.pt",
            "arm": "B0", "seed": 42,
            "stripped": ["optimizer_state (fresh empty optimizer substituted)", "replay_buffer", "rng_state"],
            "original_extra": payload.get("extra", {}),
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(exported, args.out)
    print(f"{args.out}  bytes={args.out.stat().st_size} sha256={sha256(args.out)}")
    print(f"source {args.source} sha256={src_hash}")


if __name__ == "__main__":
    main()
