"""Train DQN from YAML config."""

from __future__ import annotations

import argparse
from pathlib import Path

from cartpole_dqn.trainer import train_dqn
from cartpole_dqn.utils import load_yaml


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/base.yaml"))
    parser.add_argument("--episodes", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--run-name", type=str, default=None)
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    if args.episodes is not None:
        cfg.setdefault("training", {})["num_episodes"] = args.episodes
    if args.seed is not None:
        cfg.setdefault("project", {})["seed"] = args.seed
    if args.device is not None:
        cfg.setdefault("training", {})["device"] = args.device
    if args.run_name is not None:
        cfg.setdefault("training", {})["run_name"] = args.run_name

    summary = train_dqn(cfg)
    print("Training complete.")
    print("best_eval_mean_reward:", summary.get("best_eval_mean_reward"))
    print("final_eval_mean_reward:", summary.get("final_eval_mean_reward"))
    out = Path(cfg.get("training", {}).get("results_dir", "experiments/raw")) / "train_summary.json"
    print("summary:", out)


if __name__ == "__main__":
    main()
