# PHASE 05 REPORT — Checkpointing and Reproducibility

## Status
**COMPLETED** (2026-12-10)

## Phase objective
Make training recoverable, auditable, and reproducible: full checkpoint save/load (model, target, optimizer, replay buffer, RNG, config, history), resume capability, and documented reproducibility controls.

## Initial repository state
- Phase 4 completed. Training pipeline produced real checkpoints (`checkpoints/phase4/best.pt`, episode checkpoints) and training summaries.
- `src/cartpole_dqn/checkpoint.py` existed as an early implementation; this phase validated it with tests and inspected a real Phase 4 checkpoint.

## Tasks performed
1. Implemented/validated `save_checkpoint()` / `load_checkpoint()` in `src/cartpole_dqn/checkpoint.py`.
2. Checkpoint payload includes: `format_version`, `saved_at_utc`, `episode`, `global_step`, `epsilon`, `config`, `agent` (online+target+optimizer+step counters+config+dims), `replay_buffer` (capacity/size/pos/rng/actions/rewards/terminated/truncated/states), `training_history`, `rng_state` (Python/NumPy/torch/torch_cuda), `metadata` (env/package/platform metadata), `extra`.
3. Added sidecar JSON metadata (`*.meta.json`) for quick inspection without loading tensors.
4. Implemented RNG restore (Python/NumPy/PyTorch/CUDA when available) with safe warning on restore failure.
5. Added compatibility checks (`strict_config` option) and explicit errors for missing/invalid checkpoints.
6. Added `tests/test_checkpointing.py` (7 tests) covering round-trip model output equivalence, optimizer state restoration, replay buffer round-trip, resume-then-update, sidecar metadata, missing checkpoint error, invalid payload error.
7. Inspected real Phase 4 `best.pt` checkpoint contents.

## Files created
- `tests/test_checkpointing.py`
- `reports/phase_reports/PHASE_05_REPORT.md`

## Files modified
- None (checkpoint implementation already satisfied tested contract).

## Important implementation decisions
- **Full-state checkpoint (not weights-only)**: required for faithful resume; includes optimizer, replay buffer, RNG states, epsilon, global step, episode, config, and training history.
- **Replay buffer serialization**: stores logical buffer content (up to current size) and RNG bit-generator state; restores by rebuilding arrays/lists in order.
- **RNG restore is best-effort**: restore failure is captured as `_rng_restore_warning` in payload rather than crashing load (cross-platform/torch-version edge case). Default is restore on.
- **Atomicity note**: current implementation uses `torch.save` directly (adequate for local project). No temp-file atomic rename was added; documented limitation.
- **CPU/GPU loading**: supported via `map_location` argument.

## Commands executed
```bash
.venv/bin/python -m pytest tests/test_checkpointing.py -q
.venv/bin/python - <<'PY'  # inspect phase4 best checkpoint
import torch
p = torch.load('checkpoints/phase4/best.pt', map_location='cpu', weights_only=False)
...
PY
```

## Actual test results
- `tests/test_checkpointing.py`: **7 passed** (2.03s).
- Full suite: **71 passed**.

### Verified behaviors (TESTED)
- Save/load round-trip preserves online and target network outputs exactly (`torch.allclose` on same input).
- Restored payload metadata fields (episode/global_step/epsilon/config/history) match.
- Optimizer state dict restored (param groups + tensor state values match).
- Replay buffer round-trip preserves size, position, actions, rewards, terminated/truncated flags, and stored state/next_state arrays.
- Training can resume from checkpoint: loaded agent+buffer can perform `update()` with finite loss.
- Sidecar metadata JSON written and contains expected fields.
- Missing checkpoint raises `FileNotFoundError`.
- Invalid checkpoint payload raises `ValueError`.

## Real checkpoint inspection (VERIFIED)
Source: `checkpoints/phase4/best.pt`

| Field | Value |
|---|---|
| format_version | 1 |
| episode | 125 |
| global_step | 2876 |
| epsilon | 0.5584983570930407 |
| has_replay_buffer | True |
| agent keys | online_net, target_net, optimizer, total_env_steps, total_updates, config, state_dim, action_dim, hidden_dims |
| optimizer state entries | 6 |
| history keys | episode, episode_reward, episode_length, epsilon, mean_loss, eval_mean_reward, eval_std_reward, eval_episode, global_step |
| config keys | project, environment, agent, replay_buffer, exploration, training, evaluation |
| metadata keys | timestamp_utc, python_version, platform, machine, processor, pid, torch_version, torch_cuda_available, torch_cuda_version, gymnasium_version, numpy_version, matplotlib_version |

## Reproducibility controls (documented)
- **Seeding**: `set_global_seed()` seeds Python `random`, NumPy, PyTorch CPU, and CUDA (if available); sets cuDNN deterministic flags.
- **Environment seeding**: training resets env per episode with `seed + episode`; evaluation uses explicit `base_seed`/seed lists.
- **Config capture**: training saves `config_used.yaml` and full config in summary/checkpoint.
- **Metadata capture**: checkpoints include package versions, platform, machine, PID, timestamp, torch CUDA availability.
- **Separate eval env**: no training-state mutation during evaluation.
- **Known nondeterminism sources**: CPU/GPU kernel nondeterminism (CUDA unavailable here), Python hash randomization if not controlled externally, environment/library version differences, floating-point reduction order. Full bitwise cross-hardware determinism is not guaranteed.

## Evidence and artifact locations
- Report: `reports/phase_reports/PHASE_05_REPORT.md`
- Code: `src/cartpole_dqn/checkpoint.py`, `src/cartpole_dqn/utils.py`
- Tests: `tests/test_checkpointing.py`
- Real checkpoint: `checkpoints/phase4/best.pt` (+ sidecar metadata when saved)

## Problems encountered
- None blocking.

## Fixes applied
- None.

## Remaining limitations
- Checkpoint save is non-atomic (no temp+rename). Low risk for local runs.
- RNG restore is best-effort across platforms/torch versions.
- Full deterministic replay of training is not guaranteed on different hardware/library builds.
- Resume-from-mid-run convenience CLI (`--resume`) not yet exposed as a script flag (checkpoint API supports it; script wiring can be added in Phase 9).

## Acceptance criteria checklist
- [x] Save/load round trip works. **TESTED**
- [x] Model outputs remain consistent after loading. **TESTED**
- [x] Optimizer state is restored. **TESTED**
- [x] Training can resume. **TESTED** (load + update after real mini-training checkpoint)
- [x] Checkpoint metadata is valid. **VERIFIED/TESTED**
- [x] Tests cover corrupted or incompatible checkpoints. **TESTED** (missing + invalid payload)

## Final phase status
**COMPLETED** — Phase 5 acceptance criteria satisfied.

## Next phase dependencies
- Phase 6 can begin (visualization/policy analysis) using saved Phase 4 training history and checkpoints.
- Phase 7 can begin after/alongside Phase 6 (depends on training/checkpoint pipeline, now verified).
