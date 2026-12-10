"""Run Phase 7 hyperparameter sweep."""

from __future__ import annotations

import argparse

from cartpole_dqn.experiments import run_hyperparameter_sweep


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/sweep.yaml")
    parser.add_argument("--max-runs", type=int, default=None)
    args = parser.parse_args()
    report = run_hyperparameter_sweep(args.config, max_runs=args.max_runs)
    print("Sweep complete:", report["n_completed"], "/", report["n_runs"], "completed")


if __name__ == "__main__":
    main()
