# Rubric Mapping (Final)

| Rubric item | Points | Evidence (files/artifacts) | Status | Notes |
|---|---:|---|---|---|
| DQN with Experience Replay | 15 | `src/cartpole_dqn/replay_buffer.py`, `src/cartpole_dqn/agent.py`, `src/cartpole_dqn/network.py`; tests `tests/test_replay_buffer.py`, `tests/test_dqn_algorithm.py` | COMPLETE (TESTED) | Bellman target, replay sampling, target network implemented and unit-tested. |
| Training/Validation Split | 10 | `src/cartpole_dqn/trainer.py`, `src/cartpole_dqn/evaluation.py`; `tests/test_training.py` | COMPLETE (TESTED) | Separate eval env, no grad/buffer mutation during eval, independent seeds. |
| Clean and Commented Code | 10 | `src/cartpole_dqn/*.py`, `scripts/*.py` | COMPLETE (VERIFIED) | Modular package, type hints, docstrings, ruff clean. |
| Model Saving and Loading | 5 | `src/cartpole_dqn/checkpoint.py`; `tests/test_checkpointing.py`; `checkpoints/phase4/best.pt` | COMPLETE (TESTED) | Saves model/target/optimizer/buffer/RNG/config/history; round-trip/resume tested. |
| Learning Curves and Metrics | 10 | `reports/figures/phase4_rewards.png`, `phase4_loss.png`, `phase4_episode_length.png`, `phase4_epsilon.png`, `phase4_overview.png`; `experiments/raw/phase4_training/train_summary.json` | COMPLETE (MEASURED) | Generated from real training history. |
| Policy Visualization | 10 | `reports/figures/phase6_policy_heatmap.png`, `reports/figures/phase6_q_value_heatmap.png`; `src/cartpole_dqn/visualization.py` | COMPLETE (MEASURED) | 5 velocity slices; 2D slice caveat documented. |
| Hyperparameter Analysis | 10 | `reports/phase_reports/PHASE_07_REPORT.md`, `reports/final_report/FINAL_REPORT.md` section 6.5/7 | COMPLETE WITH LIMITATIONS (MEASURED) | Analysis grounded in measured sweep; limited budget/design. |
| Hyperparameter Testing | 10 | `configs/sweep.yaml`, `src/cartpole_dqn/experiments.py`, `experiments/raw/phase7_sweep/20261210_163410/sweep_results.json` | COMPLETE WITH LIMITATIONS (MEASURED) | 21 runs, 3 seeds, lr/hidden/buffer tested; one-factor design. |
| Architecture Comparison | 10 | `experiments/raw/phase7_arch_comparison/20261210_163842/architecture_comparison.json`, `reports/figures/phase7_architecture_comparison.png` | COMPLETE WITH LIMITATIONS (MEASURED) | Shallow/Deep/Wide, 3 seeds each, 200 eps. |
| Final Report | 5 | `reports/final_report/FINAL_REPORT.md`, `reports/final_report/FINAL_REPORT.pdf` | COMPLETE (VERIFIED) | Markdown source + PDF. |
| Cognitive Science Connection | 5 | `reports/phase_reports/PHASE_08_REPORT.md`, final report section 8 | COMPLETE (VERIFIED) | 5 required connections with limitations/citations. |
| **Total** | **100** |  | **100/100 covered (some with limitations)** | Limitations explicitly documented. |
