# PHASE 02 REPORT — Replay Buffer and Q-Network

## Status
**COMPLETED** (2026-12-10)

## Phase objective
Implement and verify the core DQN components independently: fixed-capacity replay buffer, configurable Q-network (Shallow/Deep/Wide), and epsilon-greedy action selection.

## Initial repository state
- Phase 1 completed (env spec verified, random baseline measured). See `reports/phase_reports/PHASE_01_REPORT.md`.
- `src/cartpole_dqn/replay_buffer.py`, `network.py`, `agent.py` existed as early implementations from Phase 0; this phase validated them with dedicated tests and fixed one incorrect test assumption.

## Tasks performed
1. Implemented/validated `ReplayBuffer` (capacity, circular wrap-around, uniform sampling without replacement, configurable device, float32/bool/int64 tensor outputs).
2. Preserved Gymnasium transition semantics: stores `(state, action, reward, next_state, terminated, truncated)` with `terminated` and `truncated` kept separate.
3. Implemented/validated configurable `QNetwork` MLP (state_dim/action_dim/hidden_dims/activation; batch+single input support).
4. Defined required architecture presets:
   - Shallow: `[128, 128]` (17,410 params for 4->2)
   - Deep: `[256, 128, 64]` (42,562 params)
   - Wide: `[512]` (3,586 params)
5. Implemented/validated epsilon-greedy action selection (`DQNAgent.select_action`) with no-gradient inference and configurable epsilon.
6. Implemented epsilon schedule formula `epsilon_min + (epsilon_start-epsilon_min)*exp(-t/decay_steps)` with configurable episode/step mode.
7. Added unit tests for replay buffer, networks, and agent action selection/epsilon/target-init behavior.
8. Fixed test bug (wrong parameter-count ordering assumption); reran tests.

## Files created
- `tests/test_replay_buffer.py`
- `tests/test_networks.py`
- `tests/test_agent.py`
- `reports/phase_reports/PHASE_02_REPORT.md`

## Files modified
- `tests/test_networks.py` (corrected parameter-count assertion after measuring actual preset sizes; test had assumed wide > shallow, which is false for CartPole dims).

## Important implementation decisions
- **Transition schema** includes both `terminated` and `truncated` (separately). This is required for correct DQN bootstrapping (Phase 3 uses `terminated` only).
- **ReplayBuffer storage** uses preallocated numpy arrays + python lists for state vectors; sampling uses `numpy.random.Generator.choice(..., replace=False)` for uniform sampling without replacement.
- **Device handling**: `sample(..., device=...)` returns tensors on requested device (CPU verified; API supports CUDA device strings).
- **Network validation**: rejects empty hidden dims, non-positive dims, and wrong input feature dimension.
- **Epsilon schedule**: default mode is `episode` with denominator 200 per assignment (`epsilon_t = epsilon_min + (epsilon_0-epsilon_min)*exp(-t/200)`). Step mode also supported and documented.
- **No-grad inference**: action selection wraps forward pass in `torch.no_grad()`.

## Technical details
- `ReplayBuffer.push(...)` validates state/next_state shape consistency after first insertion.
- `ReplayBuffer.sample(...)` raises on `batch_size <= 0` or `batch_size > len(buffer)`.
- `QNetwork` builds `Linear -> activation -> ... -> Linear` MLP; supports `relu/tanh/gelu`.
- Preset counts (state_dim=4, action_dim=2): shallow 17,410; deep 42,562; wide 3,586.
- `DQNAgent` owns online/target networks, Adam optimizer, epsilon RNG, and update counters.

## Commands executed
```bash
.venv/bin/python -m pytest tests/test_replay_buffer.py tests/test_networks.py tests/test_agent.py -q
# after test fix:
.venv/bin/python -m pytest tests/test_replay_buffer.py tests/test_networks.py tests/test_agent.py -q
.venv/bin/python -m pytest -q
.venv/bin/ruff check src tests
```

## Actual test results
- Phase 2 targeted tests: **34 passed** (`tests/test_replay_buffer.py`, `tests/test_networks.py`, `tests/test_agent.py`).
- Full suite after Phase 2: **45 passed** (includes Phase 0 smoke + Phase 1 env tests).
- Lint: `ruff check src tests` clean.

### Notable verified behaviors (TESTED)
- Circular wrap-around overwrites oldest transition (capacity 3, pushed 4 -> contains indices 1,2,3).
- Sampling returns correct shapes/dtypes: states (B,4) float32, actions (B,) int64, rewards (B,) float32, next_states (B,4) float32, terminated/truncated (B,) bool.
- `terminated` and `truncated` stored independently (all four combinations preserved).
- Sampling without replacement (no duplicate sampled indices in a batch).
- Invalid cases raise: zero/negative capacity, sample > size, sample 0, shape mismatch.
- Preset architectures instantiate and produce (B,2) outputs; parameter counts differ.
- Epsilon-greedy: `epsilon=1.0` explores both actions; `epsilon=0.0` greedy is deterministic; actions always in {0,1}.
- Target network initialized identical to online network and has `requires_grad=False`.

## Actual experiment results
- N/A (component/unit-test phase).

## Evidence and artifact locations
- Report: `reports/phase_reports/PHASE_02_REPORT.md`
- Implementation: `src/cartpole_dqn/replay_buffer.py`, `src/cartpole_dqn/network.py`, `src/cartpole_dqn/agent.py`
- Tests: `tests/test_replay_buffer.py`, `tests/test_networks.py`, `tests/test_agent.py`

## Problems encountered
- A new network test incorrectly assumed `wide > shallow` parameter count. Actual measured counts: wide 3,586 < shallow 17,410 < deep 42,562 (CartPole input/output dims make the single 512-wide layer smaller than two 128 layers). 

## Fixes applied
- Updated `test_architecture_parameter_counts_differ` to assert measured/expected counts and distinctness (not an incorrect ordering assumption).

## Remaining limitations
- Replay buffer stores transitions in memory (lists/arrays) and checkpoint serializes by stacking up to current size; adequate for CartPole-scale buffers (<=50k) but not optimized for very large replay.
- No prioritized replay (not required).
- CUDA tensor path not exercised in this environment (CPU-only torch); API supports device argument.

## Acceptance criteria checklist
- [x] Replay buffer tests pass. **TESTED** (12 tests)
- [x] Circular wrap-around verified. **TESTED**
- [x] Sampling shapes verified. **TESTED**
- [x] All three networks pass forward-pass tests. **TESTED**
- [x] Epsilon-greedy behavior tested. **TESTED**
- [x] No unexpected device or dtype errors. **VERIFIED** (CPU tests pass; dtypes asserted)

## Final phase status
**COMPLETED** — Phase 2 acceptance criteria satisfied.

## Next phase dependencies
- Phase 3 can begin: replay buffer, Q-network, and action selection are implemented and unit-tested.
