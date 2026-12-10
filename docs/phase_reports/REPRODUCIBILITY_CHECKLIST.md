# Reproducibility Checklist

- [x] Random seeds set (Python/NumPy/PyTorch/env) via `cartpole_dqn.utils.set_global_seed`.
- [x] Config files saved/used (`configs/base.yaml`, per-run `config.yaml`, `config_used.yaml`).
- [x] Raw results saved (`experiments/raw/`).
- [x] Aggregate results saved (`sweep_results.json`, `architecture_comparison.json`).
- [x] Training/evaluation separated (different env, no train mutation during eval).
- [x] Checkpoint includes model, target, optimizer, replay buffer, RNG, config, history.
- [x] Package versions/platform recorded in metadata.
- [x] Commands documented in README and final report.
- [x] Tests pass (`71 passed`).
- [x] Lint passes (`ruff check src tests scripts`).
- [x] Limitations/non-convergence/negative results documented.
- [x] CPU-only execution environment documented (torch 2.15.0+cpu; CUDA unavailable).
- [x] No fabricated metrics; claims labeled by evidence type in phase reports.
