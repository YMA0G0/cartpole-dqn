# PHASE 10D-B REPORT — Orthogonal Initialization (implementation + protocol preparation only)

## Status
**COMPLETED (implementation, tests, backward-compatibility validation, protocol preparation). NO TRAINING EXPERIMENT LAUNCHED.** — 2026-12-10

## 1. Question and separation
Hypothesis under test (future experiment, **not run here**): does Orthogonal
Initialization improve DQN learning stability/performance retention vs the
original PyTorch default `nn.Linear` initialization? This phase changes
**only** the initialization scheme behind an explicit opt-in. No LR annealing,
architecture, activation, optimizer, replay, target-schedule, epsilon-schedule,
or loss change was made. Nothing here presupposes it fixes directional bias
or forgetting (10D-A: those mechanisms are unresolved/untestable from 10C logs).

## 2. Implementation (files modified)
Real project root: `./`.

- `src/cartpole_dqn/network.py`
  - `QNetwork(..., initialization="default" | "orthogonal")`, default
    `"default"`; stored as `net.initialization`; invalid values raise
    `ValueError` before any layer construction/RNG use.
  - Orthogonal path (`_apply_orthogonal_initialization`, construction-time only):
    hidden `nn.Linear` weights `nn.init.orthogonal_(gain=sqrt(2))` for ReLU
    (gain 1.0 for non-ReLU activations), output-layer weight gain 1.0,
    all biases zero. Architecture, dims, activations, forward, parameter
    count unchanged.
  - `build_q_network(..., initialization="default")` and
    `build_preset_network(..., initialization="default")` pass the option
    through; preset definitions (`PRESET_ARCHITECTURES`) untouched.
  - Default path executes exactly the original construction (same layers,
    same order) — proven bit-identical in tests (Section 4.1).
- `src/cartpole_dqn/agent.py`
  - `DQNConfig.initialization: str = "default"`; `DQNAgent` passes it to both
    online and target `QNetwork` construction (target is then synced from
    online, the pre-existing pattern).
  - `agent.state_dict()` gains additive `"initialization"` key (recorded in
    checkpoints; loaders ignore it, so old checkpoints load unchanged).
- `src/cartpole_dqn/trainer.py`
  - Passes `agent.initialization` from YAML (`agent_cfg.get("initialization", "default")`)
    into `DQNConfig`. Absent key (all Phase 4/10C configs) ⇒ `"default"`.
    The scheme thus lands in `config_used.yaml`, checkpoint `config`, and
    agent state_dict metadata.
- `tests/test_phase10d_initialization.py` — new, 16 tests (Section 4).
- No other source changes. `configs/` presets and Phase 4/10C configs untouched.

## 3. RNG and initialization integrity
- Default path: zero behavioral/RNG change (test 4.1 reconstructs raw
  `nn.Sequential(nn.Linear, ReLU, …)` under the same seed and compares every
  weight/bias bitwise).
- Orthogonal path consumes RNG only during network construction
  (one orthogonal draw per Linear weight; biases set to zero without RNG).
  Verified: forward passes consume no RNG (`test_forward_consumes_no_rng`
  compares `torch.get_rng_state()` around forwards).
- Pre-existing pattern preserved: `DQNAgent` constructs a target net (RNG
  draw) then overwrites it via `load_state_dict(online)`. Under orthogonal
  init this wastes one construction draw; retained so construction order/RNG
  structure is unchanged from baseline.
- No claim of parameter matching between default and orthogonal nets: same
  seed, different schemes ⇒ different draws/consumption. The protocol uses
  independent, explicitly recorded per-run seeds (trainer seeds globally
  before agent construction).
- Initialization is recorded per run: YAML `agent.initialization`,
  checkpoint payload `agent.config.initialization` + `agent.initialization`,
  sidecar `config`.

## 4. Tests (spec items 1–13)
File: `tests/test_phase10d_initialization.py` — **16 passed**.
Full suite: **101 passed** (85 pre-existing + 16 new), `ruff check src tests scripts` clean.

| # | Spec item | Test |
|---|---|---|
| 1 | Default backward-compatible | `test_default_matches_raw_pytorch_linear_construction` (bitwise vs raw PyTorch), `test_default_is_explicit_equivalent_to_implicit` |
| 2 | Orthogonal finite | `test_orthogonal_parameters_finite` |
| 3 | Biases zero | `test_orthogonal_biases_zero` |
| 4 | Hidden orthogonality | `test_orthogonal_hidden_and_output_gains`, `test_orthogonal_rectangular_presets` — semi-orthogonality per shape (out≤in: WWᵀ=gain²I_out; out>in: WᵀW=gain²I_in) |
| 5 | Output orthogonality | same tests (gain 1.0) |
| 6 | Correct gains | same tests; explicitly asserts output row norms² = 1, not 2 |
| 7 | Same-seed reproducible | `test_orthogonal_same_seed_reproducible` |
| 8 | Different seeds differ | `test_orthogonal_different_seeds_differ` |
| 9 | Forward shape | `test_orthogonal_forward_shape` |
| 10 | Parameter count | `test_orthogonal_parameter_count_unchanged` (17,410) |
| 11 | Existing checkpoints load | `test_existing_phase10c_checkpoint_loads` (10C `best.pt` into both default and orthogonal agents, weights bitwise equal); plus manual smoke below |
| 12 | Presets unchanged | `test_presets_unchanged` (dims (128,128)/(256,128,64)/(512,), counts 17410/42562/3586, both schemes) |
| 13 | Existing suite passes | full `pytest -q`: 101 passed |

Additional: invalid scheme raises; forward consumes no RNG; agent wiring
(target == online after construction, metadata recorded); trainer YAML
passthrough end-to-end on a tiny 4-episode config (checkpoint + `config_used.yaml`
record `orthogonal`).

Checkpoint-compatibility smoke (read-only, beyond the test): Phase 4
`checkpoints/phase4/best.pt` (ep125) and Phase 10C `episode_00400.pt` both
load into an orthogonal-initialized agent (`restore_rng=False`) and forward
correctly; their payloads correctly show no `initialization` key (predate it).
No existing checkpoint was overwritten (all loads read-only; new saves only
under pytest tmp dirs).

Exact verification commands (executed):
```bash
cd .
.venv/bin/python -m pytest tests/test_phase10d_initialization.py -q   # 16 passed
.venv/bin/python -m pytest -q                                          # 101 passed
.venv/bin/python -m ruff check src tests scripts                       # All checks passed
```

## 5. Prepared experimental protocol (NOT launched)
Directory: `experiments/raw/phase10/protocol_orthogonal_vs_default/`
(`protocol_manifest.json` + 6 YAML configs generated from the Phase 10C
config). Verified pairwise diffs: control vs treatment at each seed differ
**only** in `agent.initialization` plus per-run paths/run_name. Control sets
`initialization: default` explicitly (semantically identical to the Phase 4
config — proven in §4.1; added key is the only diff vs the 10C config besides paths).

- Groups: control = default init; treatment = orthogonal init. Seeds **42, 123, 456** each.
- Identical across groups: 400 episodes, lr 1e-3, γ=0.99, batch 64, hidden
  (128,128) ReLU, buffer 10,000/min 1,000, ε schedule (1.0→0.05, episode/200),
  hard target sync 500 steps, clip 10.0, eval every 25×10 eps (ε=0),
  instrumentation every update/episode.
- Primary metrics (predefined): final eval reward; mean of final-3 eval
  checkpoints; best eval reward; retention best→final; between-seed variance.
- Secondary (from existing instrumentation): Q/TD/grad/clipping, online–target
  distance, buffer fractions/ages. Action/state/per-action-Q distributions are
  **not** collected by current instrumentation (10D-A gap) — adding that
  logging is a separate, future authorization; checkpoint buffer snapshots
  remain available as in 10D-A.

Exact future commands (prepared, **not executed** in Phase 10D):
```bash
cd .
.venv/bin/python scripts/train.py --config experiments/raw/phase10/protocol_orthogonal_vs_default/config_control_default_seed42.yaml
.venv/bin/python scripts/train.py --config experiments/raw/phase10/protocol_orthogonal_vs_default/config_control_default_seed123.yaml
.venv/bin/python scripts/train.py --config experiments/raw/phase10/protocol_orthogonal_vs_default/config_control_default_seed456.yaml
.venv/bin/python scripts/train.py --config experiments/raw/phase10/protocol_orthogonal_vs_default/config_treatment_orthogonal_seed42.yaml
.venv/bin/python scripts/train.py --config experiments/raw/phase10/protocol_orthogonal_vs_default/config_treatment_orthogonal_seed123.yaml
.venv/bin/python scripts/train.py --config experiments/raw/phase10/protocol_orthogonal_vs_default/config_treatment_orthogonal_seed456.yaml
```
Each writes only under `experiments/raw/phase10/orthogonal_vs_default/<group>_seed<seed>/`
(config, summary, JSONL logs, checkpoints). No hyperparameter selection on
eval/test episodes; the comparison is against the predefined primary metrics.

## 6. Stop-condition checks
- Phase 10C artifacts: complete and consistent (§10D-A.2); hashes unchanged after all work.
- Default initialization behavior: unchanged (bitwise test).
- Checkpoint compatibility: intact (tests + Phase 4/10C smoke loads).
- RNG/behavior surprises: none found; orthogonal RNG use is construction-only
  and documented. No learning-algorithm source change was needed — the
  treatment enters only via initialization arguments and an explicit config key.
- **No training experiment was launched.** The only training executed was the
  tiny 4-episode pytest fixture (tmp dir) validating config passthrough.
  No LR annealing, no Phase 10E, nothing beyond 10D-A/10D-B preparation.
