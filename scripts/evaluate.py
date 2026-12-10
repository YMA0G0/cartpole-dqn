"""Evaluate a saved checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path

from cartpole_dqn.agent import DQNAgent, DQNConfig
from cartpole_dqn.checkpoint import load_checkpoint
from cartpole_dqn.evaluation import evaluate_agent
from cartpole_dqn.utils import load_yaml


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/base.yaml"))
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=2000)
    parser.add_argument("--epsilon", type=float, default=0.0)
    parser.add_argument("--env-id", type=str, default="CartPole-v1")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    agent_cfg = cfg.get("agent", {})
    exp_cfg = cfg.get("exploration", {})
    hidden_dims = tuple(int(x) for x in agent_cfg.get("hidden_dims", [128, 128]))
    dqn_cfg = DQNConfig(
        gamma=float(agent_cfg.get("gamma", 0.99)),
        learning_rate=float(agent_cfg.get("learning_rate", 1e-3)),
        batch_size=int(agent_cfg.get("batch_size", 64)),
        target_update_steps=int(agent_cfg.get("target_update_steps", 500)),
        tau=agent_cfg.get("tau", None),
        max_grad_norm=float(agent_cfg.get("max_grad_norm", 10.0)),
        epsilon_start=float(exp_cfg.get("epsilon_start", 1.0)),
        epsilon_end=float(exp_cfg.get("epsilon_end", 0.05)),
        epsilon_decay_steps=int(exp_cfg.get("epsilon_decay_steps", 200)),
        epsilon_decay_mode=str(exp_cfg.get("epsilon_decay_mode", "episode")),
    )
    agent = DQNAgent(state_dim=4, action_dim=2, hidden_dims=hidden_dims, config=dqn_cfg, device="cpu")
    payload = load_checkpoint(args.checkpoint, agent=agent, map_location="cpu", restore_rng=False)
    result = evaluate_agent(agent, env_id=args.env_id, episodes=args.episodes, base_seed=args.seed, epsilon=args.epsilon)
    print("checkpoint episode:", payload.get("episode"), "global_step:", payload.get("global_step"))
    print(result.to_dict())


if __name__ == "__main__":
    main()
