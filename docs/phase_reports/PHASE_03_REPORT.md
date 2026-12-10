# PHASE 03 REPORT — Core DQN Algorithm

## Status
**COMPLETED** (2026-12-10)

## Phase objective
Implement and verify the DQN learning algorithm: online/target Q-networks, Bellman target, squared TD loss, optimizer step, gradient clipping, and target-network synchronization — with correct handling of Gymnasium `terminated` vs `truncated`.

## Initial repository state
- Phases 0–2 completed. Replay buffer, Q-network presets, epsilon-greedy action selection, and epsilon schedule were implemented and unit-tested.
- `src/cartpole_dqn/agent.py` contained early DQNAgent implementation; this phase added dedicated algorithm tests and verified correctness.

## Tasks performed
1. Verified online Q-network and target Q-network initialization (same initial weights; target params `requires_grad=False`).
2. Verified Bellman target computation: `y = r + gamma * max_a' Q_target(s',a') * (1 - terminated)`.
3. Verified critical masking rule: bootstrap uses `terminated` only; `truncated` does **not** mask bootstrap.
4. Verified squared TD-error loss / MSE objective (`nn.MSELoss`) over selected-action Q-values.
5. Verified optimizer step updates online parameters only.
6. Verified gradient clipping (`clip_grad_norm_`, configured `max_grad_norm`).
7. Verified target synchronization: hard update on configured env-step multiple; optional soft update (`tau`).
8. Ran synthetic convergence sanity check (gamma=0, constant reward target) showing loss decreases.
9. Added `tests/test_dqn_algorithm.py` and executed.

## Files created
- `tests/test_dqn_algorithm.py`
- `reports/phase_reports/PHASE_03_REPORT.md`

## Files modified
- None (agent implementation already satisfied the tested contract).

## Important implementation decisions
- **Bootstrap mask uses `terminated` only** (`not_terminated = (~terminated.bool()).float()`). Truncated transitions remain bootstrapped, preserving value estimates across time-limit cutoffs.
- **Target network has no gradients**: parameters explicitly `requires_grad_(False)`; target forward pass wrapped in `torch.no_grad()`.
- **Target update strategy**: configurable. Default is hard sync every `target_update_steps` environment steps (`env_step % target_update_steps == 0`). Optional soft update when `tau` is set (`theta_target <- (1-tau)*theta_target + tau*theta_online`) on every call.
- **Loss**: mean squared TD error via `torch.nn.MSELoss()` over minibatch.
- **Gradient clipping**: `torch.nn.utils.clip_grad_norm_` with `max_grad_norm` (default 10.0); returned metric reports pre-clip norm from PyTorch API.
- **Action-value selection**: `q_all.gather(1, actions.unsqueeze(1)).squeeze(1)` for selected actions.

## Technical details

### Bellman equation (implemented)
$$
y_i = r_i + \gamma \max_{a'} Q_{\theta^-}(s'_i, a') \cdot (1 - \mathbb{1}_{terminated,i})
$$

### Loss (implemented)
$$
\mathcal{L}(\theta) = \frac{1}{B}\sum_{i=1}^{B}\left(y_i - Q_\theta(s_i, a_i)\right)^2
$$

### TD error (reported)
$$
\delta_i = y_i - Q_\theta(s_i, a_i)
$$

### Why `truncated` must not mask bootstrap
A truncation means the episode was cut by a time limit (e.g., 500 steps in CartPole-v1). The state is not terminal in the MDP dynamics; the agent could have continued collecting reward. Masking on truncation would incorrectly force $V(s')=0$ and bias targets downward. A true `terminated` transition (pole fell / cart out of bounds) has no meaningful bootstrap target.

## Commands executed
```bash
.venv/bin/python -m pytest tests/test_dqn_algorithm.py -q
.venv/bin/python -m pytest -q
```

## Actual test results
- `tests/test_dqn_algorithm.py`: **12 passed**.
- Full suite: **57 passed** (4 smoke + 7 env + 12 replay + 13 network + 9 agent + 12 dqn algorithm).

### Verified behaviors (TESTED)
- Non-terminal target: `r + gamma*max_a'Q_target(s',a')` computed exactly (gamma=0.5, max_next_q=2.0 -> 1+1, 0+1, -1+1).
- Terminal target: bootstrap masked when `terminated=True` (target == reward only).
- Truncated case: with `terminated=False`, bootstrap is applied (target includes gamma*max_next_q). Test also documents that incorrectly passing terminated=True would wrongly suppress bootstrap.
- Target network parameters have `requires_grad=False`.
- `sync_target_network()` copies online weights exactly.
- Hard target update triggers only on configured step multiple (step 3: no; step 5: yes).
- Soft update applies Polyak averaging (`tau=0.1`, target 0.0, online 1.0 -> target 0.1).
- `update()` returns finite metrics (`loss`, `q_mean`, `q_max`, `target_mean`, `td_error_abs_mean`, `grad_norm`).
- `update()` changes online parameters.
- `update()` does **not** modify target network parameters.
- Gradient clipping path executes with finite loss/metrics (`max_grad_norm=0.001`).
- Synthetic sanity training (gamma=0 terminal targets) reduces mean loss over last 10 updates vs first 10.

## Actual experiment results
- N/A (algorithm unit/synthetic tests only; no CartPole training run claimed here).

## Evidence and artifact locations
- Report: `reports/phase_reports/PHASE_03_REPORT.md`
- Implementation: `src/cartpole_dqn/agent.py` (`compute_td_targets`, `update`, `maybe_update_target`, `sync_target_network`)
- Tests: `tests/test_dqn_algorithm.py`

## Problems encountered
- None.

## Fixes applied
- None.

## Remaining limitations
- Double DQN not implemented (vanilla DQN is the assignment baseline; documented as possible improvement, not required).
- No prioritized replay.
- Soft update applies on every `maybe_update_target` call when `tau` is set (caller controls frequency); hard update is step-multiple based.
- Full training behavior (learning curves/convergence) is validated in Phase 4.

## Acceptance criteria checklist
- [x] Bellman targets mathematically verified. **TESTED**
- [x] Terminal transitions do not bootstrap. **TESTED**
- [x] Truncated transitions bootstrap correctly. **TESTED**
- [x] Target network does not receive gradients. **TESTED**
- [x] Online-network parameters update. **TESTED**
- [x] Gradient clipping works. **TESTED** (path exercised; finite outputs)
- [x] Loss is finite. **TESTED**
- [x] Unit tests cover edge cases. **TESTED**

## Final phase status
**COMPLETED** — Phase 3 acceptance criteria satisfied.

## Next phase dependencies
- Phase 4 can begin: DQN update/target logic is verified; training loop integration is next.
