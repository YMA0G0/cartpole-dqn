# PHASE 01 REPORT — Environment and Random Baseline

## Status
**COMPLETED** (2026-12-10)

## Phase objective
Understand CartPole as an MDP, verify the Gymnasium interface, document state/action spaces and termination semantics, implement a reproducible random baseline, and save measured baseline artifacts.

## Initial repository state
- Phase 0 completed and gate-passed (4 smoke tests passed, ruff clean). See `reports/phase_reports/PHASE_00_REPORT.md`.
- `src/cartpole_dqn/environment.py` existed as an early skeleton; enhanced in this phase with `EnvSpec.to_dict()`, seeding of action space, state descriptions, and `run_random_policy()`.

## Tasks performed
1. Verified `CartPole-v1` initialization via Gymnasium 1.4.0 (5-value `step` API).
2. Documented/encoded environment spec (`state_dim=4`, `action_dim=2`, obs bounds, max_episode_steps=500, reward/termination/truncation descriptions).
3. Documented the four state variables (name, meaning, range/bounds).
4. Implemented random baseline runner (`run_random_policy`) with explicit seeding.
5. Ran 10-episode random baseline (seed=42) and saved machine-readable JSON + histogram.
6. Added Phase 1 tests (`tests/test_environment.py`) covering spec, reset/step types, seeding reproducibility, action names, baseline metrics/reproducibility.
7. Ran tests and lint.

## Files created
- `tests/test_environment.py`
- `scripts/run_random_baseline.py`
- `experiments/raw/phase1_baseline/random_baseline.json` (generated artifact)
- `reports/figures/phase1_random_baseline_histogram.png` (generated artifact)
- `reports/phase_reports/PHASE_01_REPORT.md` (this report)

## Files modified
- `src/cartpole_dqn/environment.py` (added `STATE_DESCRIPTIONS`, `EnvSpec.to_dict()`, action-space seeding, `run_random_policy()`, clarified termination/truncation text)

## Important implementation decisions
- **Gymnasium 5-value API only**: `step_env()` returns `(obs, reward, terminated, truncated, info)` and never conflates the last two flags.
- **Termination vs truncation documented explicitly**:
  - `terminated=True`: pole angle exceeds ~±12° (±0.2095 rad) or cart position exceeds ±2.4 (failure terminal state).
  - `truncated=True`: time limit (`max_episode_steps=500`) reached; not an environment failure terminal state. This matters for DQN bootstrap masking (handled in Phase 3/agent).
- **Seeding**: `make_env` seeds reset + action space; `run_random_policy` uses `seed + episode` per episode reset for reproducibility.
- **Baseline saved as JSON** (machine-readable) including per-episode rewards/lengths/termination reasons and full env spec.

## Technical details (verified)

### Environment spec (CartPole-v1, Gymnasium 1.4.0)
| Property | Value |
|---|---|
| Env ID | `CartPole-v1` |
| State dim | 4 |
| Action dim | 2 (Discrete) |
| Max episode steps | 500 |
| Reward | +1 for every step taken (including termination step) |
| Termination | pole angle > ±12° (±0.2095 rad) or cart position > ±2.4 |
| Truncation | time limit reached (500 steps) |

### Observation space (4D Box)
| Index | Name | Meaning | Low | High |
|---:|---|---|---:|---:|
| 0 | `cart_position` | Horizontal cart position on track (x) | -4.8 | 4.8 |
| 1 | `cart_velocity` | Cart velocity (dx/dt) | -inf | +inf |
| 2 | `pole_angle` | Pole angle from vertical, radians (+ = right) | -0.41887903 (~-24°) | 0.41887903 (~+24°) |
| 3 | `pole_angular_velocity` | Pole angular velocity (dtheta/dt), rad/s | -inf | +inf |

Note: observation bounds are the space bounds; termination thresholds for cart position (±2.4) and pole angle (±0.2095 rad / ±12°) are stricter than the declared observation limits.

### Action space
| Action | Meaning |
|---:|---|
| 0 | Push cart left |
| 1 | Push cart right |

### MDP formulation (CartPole)
- **State** $s_t \in \mathbb{R}^4$: `(cart_position, cart_velocity, pole_angle, pole_angular_velocity)`.
- **Action** $a_t \in \{0,1\}$: push left/right.
- **Transition** $s_{t+1} \sim P(\cdot|s_t,a_t)$: deterministic dynamics with emulator physics (Gymnasium).
- **Reward** $r_t = +1$ per step survived.
- **Discount** $\gamma \in (0,1)$ (configured in agent; default 0.99).
- **Termination**: failure state (`terminated=True`) when angle/position limits exceeded.
- **Truncation**: time limit (`truncated=True`) at 500 steps; trajectory cut, not a failure transition.

## Commands executed
```bash
.venv/bin/python -m pytest tests/test_smoke.py tests/test_environment.py -q
.venv/bin/python scripts/run_random_baseline.py --episodes 10 --seed 42
# inspected output artifact:
.venv/bin/python -c "from cartpole_dqn.utils import load_json; d=load_json('experiments/raw/phase1_baseline/random_baseline.json'); ..."
```

## Actual test results
- `pytest tests/test_smoke.py tests/test_environment.py -q`: **11 passed** (4 smoke + 7 environment). Exit code 0.

## Actual experiment results (MEASURED — random baseline)
Source: `experiments/raw/phase1_baseline/random_baseline.json` (seed=42, 10 episodes).

| Metric | Value |
|---|---:|
| Episodes | 10 |
| Mean reward | 29.2 |
| Std reward | 7.9473 |
| Min reward | 19.0 |
| Max reward | 46.0 |
| Mean episode length | 29.2 steps |
| Std episode length | 7.9473 |
| Termination reasons | terminated: 10/10, truncated: 0/10 |

Per-episode rewards: `[22.0, 37.0, 19.0, 26.0, 19.0, 34.0, 35.0, 46.0, 27.0, 27.0]` (from saved JSON).

Interpretation: random policy fails quickly (all episodes terminated by failure, none reached 500-step truncation). This confirms the task is non-trivial and provides the baseline for later DQN comparison.

## Evidence and artifact locations
- Report: `reports/phase_reports/PHASE_01_REPORT.md`
- Baseline JSON: `experiments/raw/phase1_baseline/random_baseline.json`
- Histogram: `reports/figures/phase1_random_baseline_histogram.png`
- Tests: `tests/test_environment.py`
- Script: `scripts/run_random_baseline.py`
- Implementation: `src/cartpole_dqn/environment.py`

## Problems encountered
- None blocking. The full JSON inspection was truncated by terminal line-length in one command; values were confirmed via targeted field read.

## Fixes applied
- N/A.

## Remaining limitations
- Baseline uses 10 episodes (meets assignment minimum); larger baseline (e.g., 100 episodes) would tighten confidence interval but is not required for this gate.
- Histogram is coarse with 10 samples; still shows the distribution and mean.

## Acceptance criteria checklist
- [x] Environment interface verified (spec/state/action/step/reset). **VERIFIED/TESTED**
- [x] Random baseline executes successfully. **MEASURED**
- [x] Results saved in machine-readable form (`random_baseline.json`). **VERIFIED**
- [x] Histogram generated (`phase1_random_baseline_histogram.png`). **VERIFIED**
- [x] State-variable explanations documented. **VERIFIED** (table above + `STATE_DESCRIPTIONS` in code)
- [x] Gymnasium five-value `step()` API used. **VERIFIED**
- [x] Termination vs truncation distinguished. **VERIFIED**

## Final phase status
**COMPLETED** — Phase 1 acceptance criteria satisfied.

## Next phase dependencies
- Phase 2 can begin: `state_dim=4`, `action_dim=2`, env API, and baseline are verified.
