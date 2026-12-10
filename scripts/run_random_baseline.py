"""Phase 1: run random baseline and save metrics/plot."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from cartpole_dqn.environment import STATE_DESCRIPTIONS, run_random_policy
from cartpole_dqn.utils import ensure_dir, env_metadata, save_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=Path("experiments/raw/phase1_baseline"))
    parser.add_argument("--fig-dir", type=Path, default=Path("reports/figures"))
    args = parser.parse_args()

    ensure_dir(args.out_dir)
    ensure_dir(args.fig_dir)

    result = run_random_policy(episodes=args.episodes, seed=args.seed)
    result["state_descriptions"] = STATE_DESCRIPTIONS
    result["metadata"] = env_metadata()

    json_path = save_json(result, args.out_dir / "random_baseline.json")

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(result["episode_rewards"], bins=min(10, max(3, args.episodes // 2)), edgecolor="black", alpha=0.8)
    ax.axvline(result["mean_reward"], linestyle="--", linewidth=1.5, label=f"mean={result['mean_reward']:.2f}")
    ax.set_title("CartPole-v1 Random Policy Baseline (Episode Returns)")
    ax.set_xlabel("Episode return")
    ax.set_ylabel("Count")
    ax.legend()
    fig.tight_layout()
    fig_path = args.fig_dir / "phase1_random_baseline_histogram.png"
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)

    print("saved:", json_path)
    print("saved:", fig_path)
    print(f"mean={result['mean_reward']:.2f} std={result['std_reward']:.2f} min={result['min_reward']:.2f} max={result['max_reward']:.2f}")


if __name__ == "__main__":
    main()
