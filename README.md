# CartPole DQN — Solving CartPole-v1 with Deep Q-Networks

A reproducible PyTorch implementation of Deep Q-Network (DQN) for
[Gymnasium](https://gymnasium.farama.org/) **CartPole-v1**, developed as a
phase-by-phase research project (foundations → DQN core → training/checkpointing →
visualization → hyperparameter/architecture studies → cognitive-science analysis →
forensic/instrumented reruns → controlled algorithm comparisons and an extended-budget
experiment). Every reported number is tied to saved run artifacts; see
[`docs/phase_reports/`](docs/phase_reports/) for the full evidence trail.

[![CartPole rollout — Phase 11 B0 final checkpoint](docs/assets/phase11_b0_final_rollout.gif)](docs/assets/phase11_b0_final_rollout.gif)

*Greedy rollout (seed 42, 500 steps) of the published **Phase 11 B0 final**
checkpoint (`checkpoints/cartpole_dqn_b0_final_inference.pt`). Evaluation is greedy
(ε=0); the episode is solved (reward 500) on this initial condition.*

## Highlights

- Vanilla DQN with experience replay, target network, gradient clipping — no
  hyperparameter tuning is hidden: the reference Phase 11 B0 configuration is
  documented below and verified against the saved configs.
- Five-seed controlled comparison (100k environment steps/seed, 100 greedy
  evaluation episodes per checkpoint) of orthogonal initialization, Double DQN,
  and soft (Polyak) target updates against the original baseline. **None of the
  three interventions improved final-checkpoint performance reliably over B0**
  (Phase 11 Track A, §[Results](#results)).
- Extended-budget + step-based-ε experiment (Track B) also did not improve
  reliably over the matched B0 baseline on paired seeds.
- Best-checkpoint selection is measured separately from final-checkpoint
  retention — the central instability finding of the project.

## Installation

Requirements: Python ≥ 3.10 (developed on 3.14), PyTorch ≥ 2.2 (CPU build is
sufficient), Gymnasium (classic-control), NumPy, matplotlib, PyYAML, imageio,
pygame, pillow. See `pyproject.toml` for exact dependency ranges.

```bash
python -m venv --system-site-packages .venv   # CPU-only PyTorch in this environment
source .venv/bin/activate
pip install -e '.[dev]'
```

## Quick start

```bash
# tests + lint
.venv/bin/python -m pytest -q
.venv/bin/python -m ruff check src tests scripts

# random baseline (Phase 1, 10 episodes, seed 42)
.venv/bin/python scripts/run_random_baseline.py --episodes 10 --seed 42

# evaluate the published inference checkpoint (greedy)
.venv/bin/python scripts/evaluate.py \
  --checkpoint checkpoints/cartpole_dqn_b0_final_inference.pt \
  --config configs/base.yaml --episodes 5 --seed 42

# train with the legacy episode-based trainer (example: 8 episodes)
.venv/bin/python scripts/train.py --config configs/base.yaml --episodes 8 --seed 42

# Phase 11 step-budget runner (single run; --run-all for a config directory)
.venv/bin/python scripts/run_phase11.py --config experiments/raw/phase11/configs/config_b0_seed42.yaml
```

CLI help: `scripts/train.py --help`, `scripts/evaluate.py --help`.
The published inference checkpoint (149 KB) is a stripped export of the Phase 11
B0 final checkpoint: optimizer state, replay buffer, and RNG state removed
(see *Checkpoint policy* below). It loads through the normal
`cartpole_dqn.checkpoint.load_checkpoint` path like any full checkpoint.

## Project structure

```
src/cartpole_dqn/     package: environment, replay_buffer, network, agent,
                      trainer, evaluation, checkpoint, visualization,
                      instrumentation, experiments, utils
configs/              base / sweep / architecture preset YAMLs
scripts/              train, evaluate, run_phase11, run_phase11_extended,
                      export_inference_checkpoint, sweep/compare/baseline CLIs
tests/                pytest suite (121 tests; 4 require local run artifacts
                      that are not published and skip automatically on a fresh clone)
docs/assets/          figures + rollout GIF used by this README
docs/phase_reports/   phase evidence reports (machine-local absolute paths
                      replaced with "." in these public copies; content otherwise
                      reproduced from the original reports)
checkpoints/          published inference checkpoint (see below)
reports/              original local phase reports, figures, final report
                      (not fully published; see docs/phase_reports/)
experiments/raw/      local measured run artifacts (not published; see below)
```

## Architecture

```
state s_t = [cart_position, cart_velocity, pole_angle, pole_angular_velocity]  (4)
   │
   ▼
Linear(4 → 128) → ReLU → Linear(128 → 128) → ReLU → Linear(128 → 2)
   │
   ▼
Q(s, push_left=0), Q(s, push_right=1)
```

| Item | Value |
|---|---|
| Input | 4-dimensional state |
| Hidden layers | [128, 128], ReLU |
| Output | 2 actions (`0 = push_left`, `1 = push_right`) |
| Parameters | 17,410 |

Architecture presets used in the earlier architecture comparison
(`src/cartpole_dqn/network.py`): shallow = [128,128] (17,410 params),
deep = [256,128,64] (42,562), wide = [512] (3,586).

## DQN algorithm (baseline B0)

- **Bellman target:** `y = r + γ · max_a′ Q_target(s′,a′) · (1 − terminated)`.
  The bootstrap mask uses **terminated only**; truncation (500-step limit) does
  not mask bootstrapping — the Gymnasium terminated/truncated distinction is
  preserved everywhere.
- **Loss:** MSE between `Q_online(s,a)` for the taken action and `y`.
- **Optimizer:** Adam, learning rate 0.001, batch size 64 sampled uniformly
  without replacement from replay.
- **Gradient clipping:** global norm clamped at 10.0.
- **Replay:** capacity 10,000, minimum size (warmup) 1,000 transitions; one
  gradient update per environment step once warmup is reached.
- **Target network:** hard synchronization every 500 environment steps
  (B1/B2 same; B3 replaces this with Polyak averaging, see experiments).
- **Exploration (training):** ε-greedy with the Phase 10C episode-based
  exponential schedule `ε(ep) = 0.05 + 0.95·exp(−ep/200)` (floor 0.05).
  Evaluation is always greedy (ε = 0).
- **Discount:** γ = 0.99. Reward is +1 per step (CartPole-v1).

Optional, separately-tested variants (off by default; see Phase 11):

- **Orthogonal initialization** (`initialization="orthogonal"`): hidden layers
  `orthogonal_(gain=√2)`, output layer `gain=1.0`, zero biases.
- **Double DQN** (`double_dqn=True`): online argmax selects `a*`, target net
  evaluates `Q_target(s′,a*)`.
- **Soft target updates** (`tau=0.005`; Phase 11 B3): Polyak averaging every
  step, no hard syncs.

## Verified baseline configuration (B0, Phase 11)

Verified against `experiments/raw/phase11/configs/config_b0_seed42.yaml`
(cloned from the Phase 10C config; per-run resolved configs and SHA-256 hashes
are recorded in `config_manifest.json` and each run's `train_summary.json`):

| Parameter | Value |
|---|---|
| Environment | CartPole-v1 (common Gymnasium definition; reward +1/step; truncation at 500 steps) |
| Adam learning rate | 0.001 |
| Gamma | 0.99 |
| Batch size | 64 |
| Replay capacity | 10,000 |
| Minimum replay size (warmup) | 1,000 |
| Hard target update interval | 500 environment steps |
| Gradient clipping (max norm) | 10.0 |
| Training budget (Phase 11 protocol) | 100,000 environment steps per seed |
| Evaluation | every 10,000 steps, 100 greedy episodes, seeds 100000–100099 |
| Architecture | [128, 128] ReLU, 17,410 params (above) |
| Initialization (B0) | PyTorch default `nn.Linear` (no custom init) |
| Target computation (B0) | standard max-target DQN (`double_dqn=False`, `tau=null`) |

The legacy episode-based trainer (`scripts/train.py`, `configs/base.yaml`) uses
the same learning parameters with an episode budget instead of a step budget;
the Phase 11 step-budget results below come from `scripts/run_phase11.py`.

## Experiment methodology (Phase 11)

- **Arms:** B0 original baseline · B1 orthogonal initialization only ·
  B2 Double DQN only · B3 soft target updates (τ=0.005) only. No arm combines
  interventions; all other learning parameters identical to B0.
- **Seeds:** 42, 123, 456, 789, 2026 (5 per arm; 20 runs total).
- **Budget:** 100,000 environment steps per seed.
- **Evaluation:** every 10,000 steps, 100 greedy episodes, identical recorded
  evaluation seeds across arms/seeds/checkpoints; best checkpoint chosen by
  validation-evaluation mean only; final checkpoint reported separately.
  No test-set tuning; no hyperparameter changes after seeing results.
- **Extended track (Track B):** B1ext — same baseline + 100k-step budget +
  linear step-based ε (1.0 → 0.1 over 20,000 steps, then 0.1), seeds
  42/123/456. This changes budget **and** exploration schedule together, so it
  cannot isolate training duration alone. It was not expanded to seeds
  789/2026 because the 3-seed paired comparison showed no reliable improvement.

## Results

### Phase 11 Track A — controlled interventions (5 seeds, 100k steps)

| Arm | Final checkpoint mean reward (across seeds) |
|---|---|
| B0 — Original DQN | **419.53** |
| B1 — Orthogonal Initialization | 360.99 |
| B2 — Double DQN | 294.56 |
| B3 — Soft Target (τ=0.005) | 291.98 |

| Arm | Final as solved seeds (500) | Notes |
|---|---|---|
| B0 | 4/5 | Final rewards: 500, 500, 500, 500, **97.66** (mean 419.53; final success rate 80%) |
| B1 | 3/5 | Paired Δ vs B0 negative on average; 1/5 seeds better |
| B2 | 2/5 | Paired Δ negative; 1/5 seeds better |
| B3 | 2/5 | Paired Δ negative; 0/5 seeds better |

**Important findings**

- **Every B0 seed reached a best validation checkpoint reward of 500** at some
  checkpoint (30k–60k steps).
- **Four of five B0 seeds finished (final checkpoint) at 500**; one B0 seed
  (2026) finished at **97.66** despite having reached 500 earlier — final mean
  **419.53**, final success rate (≥475) **80%**.
- **None of the tested interventions (B1/B2/B3) demonstrated superiority over
  B0** on paired final-checkpoint reward, best checkpoint, or success rate.
- **Best ≠ final:** all arms reached best = 500.0 in every seed, but retention
  to the final checkpoint differed. Selecting the best checkpoint is essential;
  the final checkpoint is **not** always solved.
- **Do not claim all seeds consistently converge.** One B0 seed collapses after
  reaching 500; late-training oscillation/collapse is a documented limitation
  (see below).

![Phase 11 learning curves (mean across seeds, ± across-seed std)](docs/assets/phase11_learning_curves_std.png)

*Figure: Phase 11 Track A learning curves by environment step (5 seeds/arm,
100 greedy episodes per checkpoint). B0 (baseline) is not dominated by any
intervention; late-training dips affect all arms.*

![Phase 11 paired differences vs B0](docs/assets/phase11_learning_curves_paired_diff.png)

*Figure: Paired per-seed difference vs B0 at each checkpoint (B1/B2/B3 − B0).
Negative means the intervention trails the baseline on matched seeds; bands are
across-seed std (n=5).*

### Track B — extended budget (B1ext, 3 seeds)

| Arm | Final mean (across seeds) | Best mean | Final success |
|---|---|---|---|
| B1ext (100k steps, linear step ε) | 366.71 | 500.00 | 0.640 |
| B0 restricted to same seeds (42/123/456) | 500.00 | 500.00 | 1.000 |

B1ext was **not** better than B0 on any paired seed at the final checkpoint
(0/3 better; paired Δmean −133.3); it was therefore not expanded to seeds
789/2026. Because Track B changes budget **and** the ε schedule together,
its result cannot be attributed to training duration alone.

![Track B extended-budget learning curves vs B0 (restricted seeds)](docs/assets/phase11_extended_learning_curves.png)

*Figure: Track B (B1ext) vs B0 restricted to seeds 42/123/456, mean ±
across-seed std at each 10k-step checkpoint.*

### Earlier results (for context; different protocols — do not mix with Phase 11 numbers)

- Random policy (Phase 1, 10 episodes, seed 42): **29.2 ± 7.95**.
- Original 400-episode training run (Phase 4/10C, seed 42, episode-based
  budget, ε decaying by episode): best evaluation **275.2** at episode 125,
  final evaluation **126.6** at episode 400 — the peak-then-degrade pattern
  that motivated the instrumented/forensic phases. Threshold ≥475 was never
  reached by the 400-episode run's final checkpoint.
- Phase 7 hyperparameter sweep (21 runs) and architecture comparison (9 runs)
  used 200-episode budgets; see `docs/phase_reports/PHASE_07_REPORT.md`.

![Phase 11 B0 final rewards](docs/assets/phase11_b0_final_rewards.png)

*Figure: Phase 11 B0 seed-42 training (per-episode reward, MA20) and greedy
evaluation checkpoints of the published final checkpoint's run. Evaluation
points are at recorded episodes; orange band is within-checkpoint std.*

![Phase 11 B0 final overview](docs/assets/phase11_b0_final_overview.png)

*Figure: Training overview (reward, TD loss, episode length, ε) for the
Phase 11 B0 seed-42 run whose final checkpoint is published here.*

![Policy heatmap — Phase 11 B0 final checkpoint](docs/assets/phase11_b0_final_policy_heatmap.png)

*Figure: Greedy action (argmax Q) over cart position × pole angle for five
fixed velocity slices (2D conditional slices of the 4D state space), computed
from the published final checkpoint. Colors: left (0) / right (1); contours
show Q range (`maxQ − minQ`), not a probability.*

![Q-value landscape — Phase 11 B0 final checkpoint](docs/assets/phase11_b0_final_q_value_heatmap.png)

*Figure: `max_a Q(s,a)` (estimated return) over the same slices for the
published final checkpoint. Not a calibrated probability.*

![Episode length](docs/assets/phase11_b0_final_episode_length.png) ![Training loss](docs/assets/phase11_b0_final_loss.png) ![Epsilon schedule](docs/assets/phase11_b0_final_epsilon.png)

*Figures: per-episode training length, mean TD (MSE) loss, and ε for the
Phase 11 B0 seed-42 run.*

## Reproducibility

```bash
# install (above), then:
.venv/bin/python -m pytest -q
.venv/bin/python -m ruff check src tests scripts

# published checkpoint: greedy evaluation (expect 500s on these seeds)
.venv/bin/python scripts/evaluate.py \
  --checkpoint checkpoints/cartpole_dqn_b0_final_inference.pt \
  --config configs/base.yaml --episodes 5 --seed 42

# reproduce the published inference checkpoint from the full training checkpoint
# (full checkpoint itself is not published; see Checkpoint policy)
.venv/bin/python scripts/export_inference_checkpoint.py \
  --source <path-to-full-final.pt> \
  --out checkpoints/cartpole_dqn_b0_final_inference.pt

# Phase 11 runs (long; 20 runs, CPU)
.venv/bin/python scripts/run_phase11.py --run-all experiments/raw/phase11/configs --workers 8
.venv/bin/python scripts/run_phase11_extended.py --run-all experiments/raw/phase11_extended/configs --workers 3
```

Notes:

- Determinism: training/evaluation seeds are recorded per run; CPU inference
  and training are deterministic given identical seeds/configs on the same
  PyTorch build. Results across hardware/library versions may differ.
- The Phase 11 raw run directories (`experiments/raw/phase11/**`,
  `experiments/raw/phase11_extended/**`, Phase 10C logs, Phase 7 sweeps) are
  **not** published in this repository (size); their headline results are
  reproduced above and in `docs/phase_reports/`. Per-run resolved configs and
  hashes were recorded in those artifacts.
- Figures/GIF in `docs/assets/` were generated from the published final
  checkpoint/run with `src/cartpole_dqn/visualization.py`; the renderer and
  provenance are documented in
  `docs/phase_reports/PHASE_11_B0_FINAL_VISUALIZATION.md`
  (originally generated under `experiments/visualizations/phase11/B0_final/`).

## Checkpoint policy

Published: **one** inference checkpoint,
`checkpoints/cartpole_dqn_b0_final_inference.pt` (149 KB) — the Phase 11 B0
final-policy weights with optimizer state, replay buffer, and RNG state
stripped (a fresh empty optimizer is substituted so the standard loader works
unchanged). Source full checkpoint SHA-256:
`ed857c8ea653ae024ba1427d84bfa3aa1f46beabf05f88c9457f30c80fff1205`
(0.92 MB full training checkpoint, not published).

Not published: the original full `final.pt`/`best.pt` training checkpoints
(optimizer moments + 10k-transition replay buffers + RNG), all other arms'
checkpoints, and all intermediate/periodic checkpoints. Rationale: size and
hygiene — the stripped file contains exactly the inference-relevant weights
and loads through the same utilities; full training state can be regenerated
by rerunning training (commands above, ~3 minutes/run on CPU at 100k steps
in this project's measurements, hardware-dependent).

## Limitations and known issues

- **Late-training instability / catastrophic forgetting-like behaviour:**
  policies that reach reward 500 can collapse to ~100 by the final checkpoint
  (observed in B0 seed 2026 and in several intervention seeds). Best-checkpoint
  selection mitigates but does not remove this. Do not assume the final policy
  always achieves 500.
- **Across-seed variance is large** (Phase 11 final-reward std ≈ 180–200);
  means over 5 seeds still carry substantial uncertainty. No intervention
  reduced this variance reliably.
- **Single environment / single architecture family:** results are for
  CartPole-v1 with a [128,128] ReLU MLP; architectures were compared only in
  the earlier 200-episode Phase 7 study.
- **Evaluation uses fixed recorded seeds** (paired across arms/checkpoints);
  best-checkpoint selection uses validation evaluations on those seeds. There
  is no separate held-out test set in this project; reported "best" is a
  validation-selection statistic.
- **CPU-only measurements** (torch CPU build); wall-clock times are
  hardware- and contention-dependent and are not controlled comparisons.
- **Heatmaps are 2D slices** of a 4D policy; Q-values are uncalibrated
  estimates, not probabilities or optimal-action labels.
- Known documentation caveat: an early Phase 4 report contains a stale
  re-evaluation figure (143.3) contradicted by its own verified value
  (295.05) and by the saved artifacts; the saved artifacts win (see
  Phase 10A audit).

## References

- Mnih, V. et al. (2015). *Human-level control through deep reinforcement
  learning.* Nature 518, 529–533. (DQN.)
- van Hasselt, H., Guez, A., & Silver, D. (2016). *Deep Reinforcement Learning
  with Double Q-learning.* AAAI. (Double DQN, Phase 11 B2.)
- Lillicrap, T. et al. (2015). *Continuous control with deep reinforcement
  learning.* ICLR. (Polyak/soft target averaging idea; Phase 11 B3.)
- Saxe, A. M., McClelland, J. L., & Ganguli, S. (2013). *Exact solutions to
  the nonlinear dynamics of learning in deep linear neural networks.*
  ICLR. (Orthogonal initialization; Phase 11 B1 uses this family.)
- Sutton, R. S. & Barto, A. G. (2018). *Reinforcement Learning: An
  Introduction,* 2nd ed. (TD learning, experience replay background.)
- Gymnasium Documentation — CartPole-v1. https://gymnasium.farama.org/
  (environment dynamics, termination at |x|>2.4 or |θ|>12°, 500-step truncation).

## License

MIT — see [LICENSE](LICENSE).
