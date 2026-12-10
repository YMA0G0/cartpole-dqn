# The Curious CartPole: Mastering Balance with Q-Learning
## Final Academic Report

**Course:** Computational Cognitive Science (Fall 2026)  
**Instructor:** Prof. Alaa E. Abdel-Hakim  
**Project:** The Curious CartPole — Mastering Balance with Q-Learning  
**Algorithm:** Deep Q-Network (DQN)  
**Environment:** Gymnasium `CartPole-v1`  
**Repository:** `.`  
**Report date:** 2026-12-10

---

## Abstract

This project implements a Deep Q-Network (DQN) agent for Gymnasium `CartPole-v1` using Python and PyTorch. The work covers the full engineering and scientific workflow: environment analysis, replay-buffer implementation, Q-network design, Bellman-update learning, training/validation separation, checkpointing, visualization, controlled experiments, and cognitive-science interpretation. The random baseline averaged **29.2 ± 7.95** return over 10 episodes (seed 42). A DQN agent trained for 400 episodes (seed 42, CPU) achieved a best saved-checkpoint re-evaluation mean of **295.05 ± 67.78** over 20 greedy episodes (min 226, max 500), substantially above random but below the common CartPole-v1 solved threshold (475). A one-factor hyperparameter sweep (21 runs, 3 seeds/config, 200 episodes) and architecture comparison (9 runs, 3 seeds/architecture) showed strong sensitivity to learning rate, non-trivial variance across seeds, and no stable convergence to the 475 solved criterion under the tested short-budget settings. Results are reported as measured; negative/unstable outcomes are preserved.

## 1. Introduction and Problem Statement

CartPole is a classic control task where an agent applies left/right forces to keep a pole balanced on a moving cart. The task is small enough for reproducible experimentation but rich enough to expose key reinforcement-learning issues: delayed reward, exploration, value-estimation instability, and evaluation variance.

The problem is to learn a policy $\pi(s)$ that maximizes expected discounted return:
$$
G_t = \sum_{k=0}^{\infty} \gamma^k r_{t+k+1}.
$$

This project uses DQN (Mnih et al., 2015), combining Q-learning with function approximation, experience replay, and a target network.

## 2. Background and MDP Formulation

### 2.1 CartPole state/action spaces
CartPole-v1 provides a 4D observation (Gymnasium Box) and 2 discrete actions:

| Index | State variable | Meaning | Observation bound |
|---:|---|---|---:|
| 0 | `cart_position` | cart horizontal position $x$ | [-4.8, 4.8] |
| 1 | `cart_velocity` | cart velocity $\dot{x}$ | (-inf, +inf) |
| 2 | `pole_angle` | pole angle $\theta$ (rad, + right) | [-0.4189, 0.4189] (~±24°) |
| 3 | `pole_angular_velocity` | angular velocity $\dot{\theta}$ | (-inf, +inf) |

Actions: `0 = push_left`, `1 = push_right`.

Termination/truncation (Gymnasium 5-value API):
- **terminated=True**: failure (pole angle exceeds ~±12° / ±0.2095 rad, or cart position exceeds ±2.4).
- **truncated=True**: time limit reached (`max_episode_steps=500`), not a physical failure state.

Reward: +1 per step (including termination step). This distinction is critical for correct bootstrapping.

### 2.2 MDP
- State $s_t \in \mathbb{R}^4$
- Action $a_t \in \{0,1\}$
- Transition $s_{t+1}\sim P(\cdot|s_t,a_t)$
- Reward $r_t=1$ while balancing
- Discount $\gamma=0.99$ (default)

## 3. Methodology

### 3.1 DQN algorithm
Q-function approximation:
$$
Q_\theta(s,a) \approx \mathbb{E}[G_t \mid s_t=s, a_t=a].
$$

Bellman target (implemented):
$$
y_i = r_i + \gamma \max_{a'} Q_{\theta^-}(s'_i,a')\,(1-\mathbb{1}_{terminated,i}).
$$

Loss:
$$
\mathcal{L}(\theta)=\frac{1}{B}\sum_{i=1}^{B}\left(y_i - Q_\theta(s_i,a_i)\right)^2.
$$

TD error:
$$
\delta_i = y_i - Q_\theta(s_i,a_i).
$$

### 3.2 Experience replay
A fixed-capacity circular replay buffer stores `(state, action, reward, next_state, terminated, truncated)`. Uniform random mini-batches are sampled without replacement. `terminated` and `truncated` are stored separately; bootstrap masking uses `terminated` only.

### 3.3 Epsilon-greedy exploration
$$
a_t = \begin{cases}
\text{random action}, & \text{with probability } \epsilon_t\\
\arg\max_a Q_\theta(s_t,a), & \text{otherwise}
\end{cases}
$$

Decay schedule (assignment form):
$$
\epsilon_t = \epsilon_{min} + (\epsilon_0-\epsilon_{min})e^{-t/200}, \quad t=\text{episode index (default)}.
$$

### 3.4 Target network stabilization
A separate target network $Q_{\theta^-}$ provides bootstrap targets. Implemented options: hard sync every `target_update_steps` environment steps (default 500) or optional soft Polyak update (`tau`). Gradient clipping (`max_grad_norm=10`) is applied.

### 3.5 Training/validation procedure
Training and evaluation use separate environments and seeds. Evaluation is greedy (`epsilon=0`), with no optimizer updates and no replay-buffer mutation. Metrics (episode reward/length/loss/epsilon, eval mean/std) are logged and saved.

## 4. Implementation Details

### 4.1 Repository structure
```text
src/cartpole_dqn/
  environment.py   # env spec/reset/step/random baseline
  replay_buffer.py # circular replay buffer
  network.py       # MLP Q-network + shallow/deep/wide presets
  agent.py         # DQNAgent: action selection, Bellman target, update
  trainer.py       # training loop
  evaluation.py    # greedy evaluation
  checkpoint.py    # save/load/resume
  visualization.py # curves/heatmaps/video
  experiments.py   # sweep/comparison runners
  utils.py         # seed/device/config/json helpers
scripts/           # train/evaluate/sweep/compare/baseline
tests/             # pytest suite
configs/           # base + sweep + architecture configs
reports/phase_reports/  # PHASE_00..09 evidence
experiments/raw/   # measured runs
```

### 4.2 Architecture presets
| Name | Hidden dims | Parameters (4->2) |
|---|---:|---:|
| Shallow | [128,128] | 17,410 |
| Deep | [256,128,64] | 42,562 |
| Wide | [512] | 3,586 |

### 4.3 Correctness-critical decisions
- Gymnasium 5-value API used everywhere.
- `terminated` and `truncated` stored separately; Bellman bootstrap mask uses `terminated` only.
- Target network is no-grad and synchronized by env-step schedule.
- Checkpoints save model/target/optimizer/replay/RNG/config/history.
- All reported metrics come from saved artifacts or command output.

## 5. Experimental Setup

- Python 3.14.10, torch 2.15.0+cpu, gymnasium 1.4.0, numpy 2.5.5, matplotlib 3.11.2.
- Hardware: Intel i7-13650HX (20 threads), 15 GiB RAM, NVIDIA RTX 3050 6GB present but torch CUDA unavailable (`torch.cuda.is_available()=False`); runs executed on CPU.
- Baseline: random policy, 10 episodes, seed 42.
- Main training run: 400 episodes, seed 42, base config (`configs/base.yaml` defaults), CPU.
- Sweep: one-factor-at-a-time, 3 seeds/config, 200 episodes/run, 21 runs.
- Architecture comparison: shallow/deep/wide, 3 seeds each, 200 episodes/run, 9 runs.

## 6. Results

### 6.1 Random baseline (MEASURED)
Source: `experiments/raw/phase1_baseline/random_baseline.json`.

| Metric | Value |
|---|---:|
| Episodes | 10 |
| Mean return | 29.2 |
| Std | 7.95 |
| Min / Max | 19 / 46 |
| Terminations | 10/10 terminated (0 truncated) |

### 6.2 DQN training run (MEASURED)
Source: `experiments/raw/phase4_training/train_summary.json`, `checkpoints/phase4/best.pt`.

| Metric | Value |
|---|---:|
| Episodes | 400 |
| Total env steps | 28,163 |
| Best eval mean during training (10 eps) | 275.2 (episode 125) |
| Final eval mean (episode 400, 10 eps) | 126.6 |
| Best checkpoint re-eval (20 eps, greedy, base_seed=2000) | 295.05 ± 67.78 (min 226, max 500) |

The best-checkpoint re-evaluation is **+265.85** points above random baseline mean (~10.1x), but does not meet the 475 solved threshold.

### 6.3 Learning curves
From actual Phase 4 history (`reports/figures/phase4_rewards.png`, `phase4_loss.png`, `phase4_episode_length.png`, `phase4_epsilon.png`, `phase4_overview.png`): reward improves early (peak eval around episode 125) then becomes unstable/declines by episode 400. Loss increases as Q-values grow and targets become non-trivial; this is not by itself a convergence proof.

### 6.4 Policy visualization
`reports/figures/phase6_policy_heatmap.png` shows greedy action slices over cart position × pole angle for fixed velocity slices `(-1,-2), (-0.5,-1), (0,0), (0.5,1), (1,2)`. `reports/figures/phase6_q_value_heatmap.png` shows max-Q landscapes for the same slices. A rollout GIF (`assets/videos/phase4_best_rollout.gif`) recorded a greedy episode with total reward 354 (354 steps, seed 42).

Interpretation caveat: heatmaps are 2D conditional slices of a 4D policy; they do not fully represent global policy behavior.

### 6.5 Hyperparameter sweep (MEASURED)
Source: `experiments/raw/phase7_sweep/20261210_163410/sweep_results.json` (21 runs).

| Config | LR | Hidden | Buffer | Final mean ± std | Best mean ± std | Conv. reached |
|---|---:|---|---:|---:|---:|---:|
| baseline | 0.001 | [128,128] | 10000 | 199.80 ± 44.73 | 285.80 ± 47.46 | 0/3 |
| lr high | 0.01 | [128,128] | 10000 | 74.73 ± 19.39 | 105.23 ± 50.43 | 0/3 |
| lr low | 0.0001 | [128,128] | 10000 | 308.90 ± 74.65 | 310.60 ± 72.53 | 0/3 |
| hidden 64 | 0.001 | [64,64] | 10000 | 209.50 ± 31.28 | 258.93 ± 27.00 | 0/3 |
| hidden 256 | 0.001 | [256,256] | 10000 | 135.37 ± 26.05 | 172.23 ± 32.37 | 0/3 |
| buffer 1k | 0.001 | [128,128] | 1000 | 287.57 ± 160.82 | 344.00 ± 123.46 | 1/3 |
| buffer 50k | 0.001 | [128,128] | 50000 | 199.80 ± 44.73 | 285.80 ± 47.46 | 0/3 |

### 6.6 Architecture comparison (MEASURED)
Source: `experiments/raw/phase7_arch_comparison/20261210_163842/architecture_comparison.json` (9 runs).

| Architecture | Hidden | Params | Final mean ± std | Best mean ± std | Mean duration (s) |
|---|---|---:|---:|---:|---:|
| Shallow | [128,128] | 17,410 | 199.80 ± 44.73 | 285.80 ± 47.46 | 9.57 |
| Deep | [256,128,64] | 42,562 | 137.73 ± 17.24 | 201.80 ± 41.53 | 8.92 |
| Wide | [512] | 3,586 | 211.23 ± 19.36 | 223.07 ± 10.92 | 7.86 |

## 7. Discussion

### 7.1 What worked
- The implementation is correct on key DQN mechanics: 5-value Gymnasium API, terminated/truncated separation, Bellman target masking on `terminated` only, target network, replay buffer, checkpointing, and evaluation separation.
- The agent clearly learned useful behavior relative to random baseline (295.05 vs 29.2).

### 7.2 What was unstable
- Training was noisy and not stably solved. The 400-episode run peaked then degraded.
- Hyperparameter results show high variance (especially buffer=1000). This supports the rule that single-seed results are insufficient.

### 7.3 Limitations
- CPU-only execution; no CUDA validation.
- Short budget (200 episodes) for sweep/comparison; one-factor-at-a-time, not full factorial.
- 3 seeds provide directional evidence but limited statistical power.
- No formal hypothesis tests/confidence intervals beyond mean/std.
- No solved-threshold guarantee; best policy is improved but not consistently optimal.
- Policy heatmaps are conditional 2D slices.

## 8. Cognitive Science Connections

### 8.1 Reward prediction error / dopamine
Implemented TD error $\delta_i = y_i - Q_\theta(s_i,a_i)$ is a computational reward-prediction-error signal. It is analogous to dopaminergic RPE theories (Schultz et al., 1997) but not a biological model of dopamine neurons.

### 8.2 Experience replay / hippocampal consolidation
The replay buffer reuses past transitions by random sampling, analogous in function to hippocampal replay/consolidation (Foster & Wilson, 2006). It lacks biological structure, sleep stages, and neural circuitry.

### 8.3 Exploration vs. exploitation
Epsilon-greedy implements a simple explore/exploit tradeoff. It captures the tension but is not equivalent to uncertainty-directed or curiosity-driven biological exploration (Daw et al., 2006).

### 8.4 Value estimation / OFC
Q-values estimate expected discounted action value and guide choice, loosely analogous to value representations studied in OFC (Padoa-Schioppa & Assad, 2006). DQN values are task-specific learned scalars, not calibrated probabilities.

### 8.5 Model-free vs. model-based
This DQN is model-free: it learns cached action values from sampled transitions without learning environment dynamics or planning rollouts. This maps conceptually to model-free/habitual learning distinctions (Daw et al., 2005), not to a one-to-one brain-region equivalence.

## 9. Conclusion and Future Work

The project delivers a complete, tested, reproducible DQN codebase and measured evidence for CartPole-v1. The agent learned substantially above random baseline, but did not achieve stable solved performance under the tested budget. The most important engineering outcome is correctness of the RL mechanics (especially terminated/truncation handling and evaluation separation); the most important scientific outcome is that hyperparameters and random seeds materially affect stability.

Future work: longer runs (>=600 episodes), more seeds, full factorial sweep, Double DQN / Dueling DQN, prioritized replay, soft-target tuning, and automated CI.

## 10. Reproducibility Appendix

### Commands
```bash
# setup
python -m venv --system-site-packages .venv
source .venv/bin/activate
pip install -e '.[dev]'

# tests/lint
python -m pytest -q
ruff check src tests scripts

# baseline
python scripts/run_random_baseline.py --episodes 10 --seed 42

# train
python scripts/train.py --config configs/base.yaml

# evaluate
python scripts/evaluate.py --checkpoint checkpoints/phase4/best.pt --config configs/base.yaml --episodes 20 --seed 2000

# sweep / compare
python scripts/run_sweep.py --config configs/sweep.yaml
python scripts/compare_architectures.py --config configs/sweep.yaml
```

### Artifact map
- Phase reports: `reports/phase_reports/PHASE_00_REPORT.md` ... `PHASE_09_REPORT.md`
- Baseline: `experiments/raw/phase1_baseline/random_baseline.json`
- Training: `experiments/raw/phase4_training/train_summary.json`
- Best checkpoint: `checkpoints/phase4/best.pt`
- Figures: `reports/figures/`
- Video: `assets/videos/phase4_best_rollout.gif`
- Sweep: `experiments/raw/phase7_sweep/20261210_163410/`
- Architecture comparison: `experiments/raw/phase7_arch_comparison/20261210_163842/`

## 11. References

- Mnih, V., Kavukcuoglu, K., Silver, D., et al. (2015). Human-level control through deep reinforcement learning. *Nature*, 518, 529–533.
- Sutton, R. S., & Barto, A. G. (2018). *Reinforcement Learning: An Introduction* (2nd ed.). MIT Press.
- Lin, L.-J. (1992). Self-improving reactive agents based on reinforcement learning, planning and teaching. *Machine Learning*, 8, 293–321.
- Schultz, W., Dayan, P., & Montague, P. R. (1997). A neural substrate of prediction and reward. *Science*, 275(5306), 1593–1599.
- Foster, D. J., & Wilson, M. A. (2006). Reverse replay of behavioural sequences in hippocampal place cells during the awake state. *Nature*, 440, 680–683.
- O'Neill, J., Pleydell-Bouverie, B., Dupret, D., & Csicsvari, J. (2010). Play it again: reactivation of waking experience and memory. *Trends in Neurosciences*, 33(5), 220–229.
- Daw, N. D., Niv, Y., & Dayan, P. (2005). Uncertainty-based competition between prefrontal and dorsolateral striatal systems for behavioral control. *Nature Neuroscience*, 8, 1704–1711.
- Daw, N. D., O'Doherty, J. P., Dayan, P., Seymour, B., & Dolan, R. J. (2006). Cortical substrates for exploratory decisions in humans. *Nature*, 441, 876–879.
- Padoa-Schioppa, C., & Assad, J. A. (2006). Neurons in the orbitofrontal cortex encode economic value. *Nature*, 441, 223–226.
- Wallis, J. D. (2007). Orbitofrontal cortex and its contribution to decision-making. *Annual Review of Neuroscience*, 30, 31–56.
- Dolan, R. J., & Dayan, P. (2013). Goals and habits in the brain. *Neuron*, 80(2), 312–325.
