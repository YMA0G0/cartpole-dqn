# PHASE 10C REPORT — Instrumented Baseline Reproduction (Seed 42)

## Status
**COMPLETED (one instrumented baseline reproduction run + verification; no tuning, no Phase 10D)** — 2026-12-10

## Scope / constraints honored
- Phase 10B was accepted before execution; Phase 10A/10B reports inspected.
- Exactly **one** baseline reproduction run executed: seed `42`.
- No additional seeds launched. No hyperparameter tuning. No architecture/optimizer/loss/replay-sampling/epsilon-schedule/target-update/training-loop-order changes.
- No additional random-number consumption introduced by instrumentation (Phase 10B tests cover RNG non-consumption; Phase 10C used same training path with observational logging).
- Learning algorithm unchanged; Phase 10B instrumentation enabled only for observation.
- All Phase 10C outputs written under `experiments/raw/phase10/baseline_seed42/` (isolated). New checkpoints saved separately there.
- Original Phase 4 artifacts untouched (`experiments/raw/phase4_training/*`, `checkpoints/phase4/*`, prior reports).
- No causal claims made.

## 1. Pre-execution config verification (authoritative)

Authoritative source compared before run:
- `experiments/raw/phase4_training/config_used.yaml`
- `checkpoints/phase4/best.pt.meta.json`
- `experiments/raw/phase4_training/train_summary.json`
- `reports/phase_reports/PHASE_04_REPORT.md`

Discrepancy check: **NONE** found between required Phase 10C parameters and Phase 4 evidence. Learning-relevant config was deep-copied from Phase 4 config and verified identical before execution (only allowed path changes + instrumentation block added).

### Exact effective configuration (used for run)

```json
{
  "project": {"name": "cartpole-dqn", "env_id": "CartPole-v1", "seed": 42},
  "environment": {"env_id": "CartPole-v1", "max_episode_steps": 500},
  "agent": {
    "gamma": 0.99,
    "learning_rate": 0.001,
    "batch_size": 64,
    "hidden_dims": [128, 128],
    "activation": "relu",
    "target_update_steps": 500,
    "tau": null,
    "max_grad_norm": 10.0
  },
  "replay_buffer": {"capacity": 10000, "min_size": 1000},
  "exploration": {
    "epsilon_start": 1.0,
    "epsilon_end": 0.05,
    "epsilon_decay_steps": 200,
    "epsilon_decay_mode": "episode"
  },
  "training": {
    "num_episodes": 400,
    "max_steps_per_episode": 500,
    "eval_every_episodes": 25,
    "eval_episodes": 10,
    "save_every_episodes": 100,
    "log_every_episodes": 25,
    "device": "cpu",
    "checkpoint_dir": "experiments/raw/phase10/baseline_seed42/checkpoints",
    "results_dir": "experiments/raw/phase10/baseline_seed42"
  },
  "evaluation": {"episodes": 10, "epsilon": 0.0},
  "instrumentation": {
    "enabled": true,
    "output_dir": "experiments/raw/phase10",
    "run_name": "baseline_seed42",
    "log_interval_updates": 1,
    "log_interval_episodes": 1,
    "save_update_records": true,
    "save_episode_summaries": true,
    "save_target_sync_events": true,
    "save_eval_episode_records": true
  }
}
```

Allowed differences from Phase 4 config: only `training.checkpoint_dir`, `training.results_dir`, and top-level `instrumentation` block. All learning parameters identical (programmatically asserted before run).

### Instrumentation frequency (chosen/documented before start)
- `log_interval_updates=1` (every optimizer update) — chosen for full Phase 10C/10D diagnostic resolution; expected ~27k updates based on Phase 4 (`28163-999=27164`) is small enough for JSONL.
- `log_interval_episodes=1` (every episode).
- Target sync events: every actual sync.
- Eval episode records: every evaluation episode when evaluation runs.
- No diagnostics silently omitted.

## 2. Exact commands executed

Preflight / config verification:
```bash
cd . && echo "===CONFIG===" && cat experiments/raw/phase4_training/config_used.yaml && echo "===META===" && cat checkpoints/phase4/best.pt.meta.json && echo "===SUMMARY_KEYS===" && .venv/bin/python - <<'PY'
from cartpole_dqn.utils import load_json
s=load_json('experiments/raw/phase4_training/train_summary.json')
print({k:(len(v) if isinstance(v,list) else type(v).__name__) for k,v in s.items() if k!='history'})
h=s['history']
print({k:len(v) for k,v in h.items()})
print('episodes', s['config']['training']['num_episodes'])
print('eval_every', s['config']['training']['eval_every_episodes'])
print('eval_episodes', s['config']['training']['eval_episodes'])
print('max_steps', s['config']['training']['max_steps_per_episode'])
print('total_env_steps', s['total_env_steps'])
print('best_eval', s['best_eval_mean_reward'])
print('final_eval', s['final_eval_mean_reward'])
print('final_reward', s['final_episode_reward'])
PY
```

```bash
cd . && sed -n '1,120p' reports/phase_reports/PHASE_04_REPORT.md
```

```bash
cd . && ls experiments/raw/phase10/ && echo "===" && test ! -e experiments/raw/phase10/baseline_seed42 && echo "baseline_seed42 does not exist"
```

```bash
cd . && .venv/bin/python - <<'PY'
import copy, json
from cartpole_dqn.utils import load_yaml, save_yaml

orig = load_yaml('experiments/raw/phase4_training/config_used.yaml')
cfg = copy.deepcopy(orig)

# Isolated output paths (required). No learning-parameter changes.
cfg.setdefault('training', {})['checkpoint_dir'] = 'experiments/raw/phase10/baseline_seed42/checkpoints'
cfg['training']['results_dir'] = 'experiments/raw/phase10/baseline_seed42'

# Phase 10B instrumentation (observational only; default off). Chosen frequency documented.
cfg['instrumentation'] = {
    'enabled': True,
    'output_dir': 'experiments/raw/phase10',
    'run_name': 'baseline_seed42',
    # Full per-update logging: ~27k updates expected (Phase 4 had 27164). Small JSONL rows; full resolution for 10C/10D analysis.
    'log_interval_updates': 1,
    'log_interval_episodes': 1,
    'save_update_records': True,
    'save_episode_summaries': True,
    'save_target_sync_events': True,
    'save_eval_episode_records': True,
}

# Verify learning-relevant config is identical to Phase 4 except allowed path keys.
orig_cmp = copy.deepcopy(orig)
cfg_cmp = copy.deepcopy(cfg)
# allowed differences: training.checkpoint_dir, training.results_dir, top-level instrumentation
orig_cmp['training'].pop('checkpoint_dir', None)
orig_cmp['training'].pop('results_dir', None)
cfg_cmp['training'].pop('checkpoint_dir', None)
cfg_cmp['training'].pop('results_dir', None)
cfg_cmp.pop('instrumentation', None)

print('LEARNING_CONFIG_IDENTICAL:', orig_cmp == cfg_cmp)
if orig_cmp != cfg_cmp:
    # show diff
    import difflib, pprint
    o = json.dumps(orig_cmp, indent=2, sort_keys=True).splitlines()
    c = json.dumps(cfg_cmp, indent=2, sort_keys=True).splitlines()
    for line in difflib.unified_diff(o,c,fromfile='orig',tofile='new'):
        print(line)
    raise SystemExit(2)

# Print effective config
print('---EFFECTIVE CONFIG---')
print(json.dumps(cfg, indent=2))
PY
```

Actual Phase 10C run (single baseline reproduction, seed 42):
```bash
cd . && .venv/bin/python - <<'PY'
import copy, json, time
from cartpole_dqn.trainer import train_dqn
from cartpole_dqn.utils import load_yaml, save_json

orig = load_yaml('experiments/raw/phase4_training/config_used.yaml')
cfg = copy.deepcopy(orig)
cfg.setdefault('training', {})['checkpoint_dir'] = 'experiments/raw/phase10/baseline_seed42/checkpoints'
cfg['training']['results_dir'] = 'experiments/raw/phase10/baseline_seed42'
cfg['instrumentation'] = {
    'enabled': True,
    'output_dir': 'experiments/raw/phase10',
    'run_name': 'baseline_seed42',
    'log_interval_updates': 1,
    'log_interval_episodes': 1,
    'save_update_records': True,
    'save_episode_summaries': True,
    'save_target_sync_events': True,
    'save_eval_episode_records': True,
}

# Final preflight identity check
orig_cmp = copy.deepcopy(orig)
cfg_cmp = copy.deepcopy(cfg)
orig_cmp['training'].pop('checkpoint_dir', None)
orig_cmp['training'].pop('results_dir', None)
cfg_cmp['training'].pop('checkpoint_dir', None)
cfg_cmp['training'].pop('results_dir', None)
cfg_cmp.pop('instrumentation', None)
assert orig_cmp == cfg_cmp, 'CONFIG MISMATCH'

t0 = time.time()
summary = train_dqn(cfg)
elapsed = time.time() - t0
out = {
    'elapsed_seconds': elapsed,
    'best_eval_mean_reward': summary.get('best_eval_mean_reward'),
    'final_eval_mean_reward': summary.get('final_eval_mean_reward'),
    'final_episode_reward': summary.get('final_episode_reward'),
    'total_env_steps': summary.get('total_env_steps'),
    'instrumentation': summary.get('instrumentation'),
}
print('RESULT', json.dumps(out))
PY
```

Verification / inspection commands (post-run; no training/evaluation launched):
```bash
cd . && .venv/bin/python - <<'PY'  # compare Phase 4 vs Phase 10C summaries/histories/eval records/checkpoint metadata/file inventory
... (artifact comparison + checkpoint metadata + instrumentation file sizes) ...
PY

cd . && .venv/bin/python - <<'PY'  # diagnostic aggregates, target-sync steps, eval record checks, checkpoint load smoke
... (JSONL aggregation + target sync step check + checkpoint load smoke) ...
PY

cd . && .venv/bin/python - <<'PY'  # transition-age full-buffer sample inspection
... 
PY

cd . && .venv/bin/python - <<'PY'  # checkpoint compatibility smoke (old Phase 4 + new Phase 10C best.pt)
from cartpole_dqn.agent import DQNAgent, DQNConfig
from cartpole_dqn.checkpoint import load_checkpoint
from cartpole_dqn.replay_buffer import ReplayBuffer
... load both checkpoints ...
PY

cd . && ls -lh experiments/raw/phase10/baseline_seed42/checkpoints && echo "---" && ls -lh experiments/raw/phase10/baseline_seed42 | sort
cd . && python - <<'PY'  # exact byte sizes
...
PY
cd . && .venv/bin/python - <<'PY'  # per-eval per-episode results+seeds table
...
PY
```

QA commands (post-run):
```bash
cd . && .venv/bin/python -m pytest -q
cd . && ~/.local/bin/ruff check src tests scripts
cd . && .venv/bin/python -m pytest
```

## 3. Execution result (MEASURED)

Run output (stdout key lines):
```text
ep=   1 reward=  56.00 len= 56 eps=0.995 loss=nan buffer=   56 eval=13.6
ep=  25 reward=  11.00 len= 11 eps=0.888 loss=nan buffer=  560 eval=13.6
ep=  50 reward=  25.00 len= 25 eps=0.790 loss=0.00818 buffer= 1065 eval=21.0
ep=  75 reward=  30.00 len= 30 eps=0.703 loss=0.03294 buffer= 1609 eval=9.0
ep= 100 reward=  41.00 len= 41 eps=0.626 loss=0.06494 buffer= 2185 eval=9.6
ep= 125 reward=  32.00 len= 32 eps=0.558 loss=0.05373 buffer= 2876 eval=275.2
ep= 150 reward= 117.00 len=117 eps=0.499 loss=0.12972 buffer= 4033 eval=150.4
ep= 175 reward= 149.00 len=149 eps=0.446 loss=0.18285 buffer= 5916 eval=220.9
ep= 200 reward= 155.00 len=155 eps=0.399 loss=0.41619 buffer= 8220 eval=229.1
ep= 225 reward= 119.00 len=119 eps=0.358 loss=0.91406 buffer=10000 eval=116.7
ep= 250 reward= 100.00 len=100 eps=0.322 loss=1.42984 buffer=10000 eval=104.8
ep= 275 reward=  15.00 len= 15 eps=0.290 loss=2.13891 buffer=10000 eval=124.3
ep= 300 reward= 101.00 len=101 eps=0.262 loss=2.63122 buffer=10000 eval=187.3
ep= 325 reward= 223.00 len=223 eps=0.237 loss=2.51685 buffer=10000 eval=104.8
ep= 350 reward=  19.00 len= 19 eps=0.215 loss=2.90489 buffer=10000 eval=90.1
ep= 375 reward= 134.00 len=134 eps=0.196 loss=1.70496 buffer=10000 eval=144.4
ep= 400 reward=  44.00 len= 44 eps=0.179 loss=1.97782 buffer=10000 eval=126.6
RESULT {"elapsed_seconds": 48.59849548339844, "best_eval_mean_reward": 275.2, "final_eval_mean_reward": 126.6, "final_episode_reward": 44.0, "total_env_steps": 28163, "instrumentation": {"enabled": true, "run_dir": "experiments/raw/phase10/baseline_seed42", "update_records_written": 27164, "episode_summaries_written": 400, "target_sync_events_written": 55, "eval_episode_records_written": 170, "manifest_path": "experiments/raw/phase10/baseline_seed42/instrumentation_manifest.json"}}
```

Final measured outcomes:
- Final training reward (episode 400): **44.0**
- Final training episode length: **44**
- Total environment steps: **28163**
- Best evaluation mean reward: **275.2** (episode 125)
- Final evaluation mean reward (episode 400): **126.6**
- Runtime (wall): **48.598 s** (single run, includes instrumentation writes)

## 4. Comparison against original Phase 4 run (MEASURED)

| Metric | Original Phase 4 | Phase 10C (instrumented) | Equal? |
|---|---:|---:|---:|
| best_eval_mean_reward | 275.2 | 275.2 | Yes |
| final_eval_mean_reward | 126.6 | 126.6 | Yes |
| final_episode_reward | 44.0 | 44.0 | Yes |
| total_env_steps | 28163 | 28163 | Yes |
| state_dim | 4 | 4 | Yes |
| action_dim | 2 | 2 | Yes |
| num_parameters | 17410 | 17410 | Yes |
| device | cpu | cpu | Yes |

Shared history fields compared element-wise (`episode`, `episode_reward`, `episode_length`, `epsilon`, `mean_loss`, `eval_mean_reward`, `eval_std_reward`, `eval_episode`, `global_step`; lengths 400/400/400/400/400/17/17/17/400): **all exactly equal**.

Additional Phase 10C-only history fields (additive, not present in original): `mean_q_value`, `mean_target_q_value`, `mean_td_error`, `mean_td_error_abs`, `mean_grad_norm_before_clip`, `mean_grad_norm_after_clip`, `grad_clipped_fraction`, `updates_per_episode`, `replay_size`, `eval_episode_rewards`, `eval_episode_lengths`, `eval_episode_seeds`.

## 5. Per-evaluation episode results and actual seeds (MEASURED)

Evaluation cadence: episodes 1,25,50,75,100,125,150,175,200,225,250,275,300,325,350,375,400 (17 checkpoints), 10 greedy episodes each, `epsilon=0.0`, base seed scheme `10000 + seed` (actual seeds 10042..10051 per checkpoint; same seed set reused each eval checkpoint as in original code).

| Eval episode | Mean | Std | Min | Max | Seeds | Per-episode rewards | Per-episode lengths |
|---:|---:|---:|---:|---:|---|---|---|
| 1 | 13.6 | 3.639 | 8 | 19 | [10042,10043,10044,10045,10046,10047,10048,10049,10050,10051] | [8,10,10,15,14,10,18,16,19,16] | [8,10,10,15,14,10,18,16,19,16] |
| 25 | 13.6 | 3.639 | 8 | 19 | [10042,10043,10044,10045,10046,10047,10048,10049,10050,10051] | [8,10,10,15,14,10,18,16,19,16] | [8,10,10,15,14,10,18,16,19,16] |
| 50 | 21.0 | 4.313 | 16 | 28 | [10042,10043,10044,10045,10046,10047,10048,10049,10050,10051] | [17,28,26,18,16,27,22,18,21,17] | [17,28,26,18,16,27,22,18,21,17] |
| 75 | 9.0 | 0.775 | 8 | 10 | [10042,10043,10044,10045,10046,10047,10048,10049,10050,10051] | [8,10,10,9,8,10,9,9,9,8] | [8,10,10,9,8,10,9,9,9,8] |
| 100 | 9.6 | 0.663 | 9 | 11 | [10042,10043,10044,10045,10046,10047,10048,10049,10050,10051] | [10,9,9,10,11,9,9,10,9,10] | [10,9,9,10,11,9,9,10,9,10] |
| 125 | 275.2 | 25.833 | 243 | 316 | [10042,10043,10044,10045,10046,10047,10048,10049,10050,10051] | [316,260,256,296,299,251,269,310,243,252] | [316,260,256,296,299,251,269,310,243,252] |
| 150 | 150.4 | 24.295 | 124 | 206 | [10042,10043,10044,10045,10046,10047,10048,10049,10050,10051] | [138,172,140,124,206,126,138,168,134,158] | [138,172,140,124,206,126,138,168,134,158] |
| 175 | 220.9 | 35.633 | 170 | 296 | [10042,10043,10044,10045,10046,10047,10048,10049,10050,10051] | [263,227,211,296,200,170,205,244,188,205] | [263,227,211,296,200,170,205,244,188,205] |
| 200 | 229.1 | 97.745 | 142 | 424 | [10042,10043,10044,10045,10046,10047,10048,10049,10050,10051] | [145,344,424,149,142,215,337,152,228,155] | [145,344,424,149,142,215,337,152,228,155] |
| 225 | 116.7 | 2.452 | 113 | 121 | [10042,10043,10044,10045,10046,10047,10048,10049,10050,10051] | [115,119,118,113,116,121,118,113,118,116] | [115,119,118,113,116,121,118,113,118,116] |
| 250 | 104.8 | 2.600 | 100 | 108 | [10042,10043,10044,10045,10046,10047,10048,10049,10050,10051] | [102,105,107,100,104,108,106,106,108,102] | [102,105,107,100,104,108,106,106,108,102] |
| 275 | 124.3 | 12.313 | 108 | 144 | [10042,10043,10044,10045,10046,10047,10048,10049,10050,10051] | [117,144,142,118,116,108,112,118,136,132] | [117,144,142,118,116,108,112,118,136,132] |
| 300 | 187.3 | 27.255 | 151 | 252 | [10042,10043,10044,10045,10046,10047,10048,10049,10050,10051] | [172,167,188,179,252,211,164,151,194,195] | [172,167,188,179,252,211,164,151,194,195] |
| 325 | 104.8 | 3.789 | 99 | 110 | [10042,10043,10044,10045,10046,10047,10048,10049,10050,10051] | [109,99,102,110,107,99,104,108,103,107] | [109,99,102,110,107,99,104,108,103,107] |
| 350 | 90.1 | 3.700 | 85 | 95 | [10042,10043,10044,10045,10046,10047,10048,10049,10050,10051] | [95,85,88,92,95,86,87,94,87,92] | [95,85,88,92,95,86,87,94,87,92] |
| 375 | 144.4 | 5.064 | 135 | 154 | [10042,10043,10044,10045,10046,10047,10048,10049,10050,10051] | [140,146,145,135,146,154,150,140,144,144] | [140,146,145,135,146,154,150,140,144,144] |
| 400 | 126.6 | 3.826 | 121 | 135 | [10042,10043,10044,10045,10046,10047,10048,10049,10050,10051] | [121,129,129,122,126,135,128,125,127,124] | [121,129,129,122,126,135,128,125,127,124] |

Per-episode records also persisted as structured JSONL: `experiments/raw/phase10/baseline_seed42/eval_episode_records.jsonl` (170 rows).

## 6. Checkpoint metadata and compatibility

New Phase 10C checkpoints (isolated): `experiments/raw/phase10/baseline_seed42/checkpoints/`
- `best.pt` (+ `.meta.json`): episode 125, global_step 2876, epsilon 0.5584983570930407, `extra.best_eval_mean_reward=275.2`, `has_replay_buffer=true`, replay buffer size 2876 / capacity 10000.
- `episode_00100.pt`, `episode_00200.pt`, `episode_00300.pt`, `episode_00400.pt` (+ meta sidecars).

Compatibility smoke (no evaluation/training): both original and new best checkpoints loaded successfully with current code (`restore_rng=False`):
- `checkpoints/phase4/best.pt` -> OK, episode=125, global_step=2876, buffer_size=2876, seed=42.
- `experiments/raw/phase10/baseline_seed42/checkpoints/best.pt` -> OK, episode=125, global_step=2876, buffer_size=2876, seed=42.

Checkpoint format unchanged (additive training-history keys stored in payload are backward-compatible).

## 7. Diagnostics artifact inventory and sizes (MEASURED)

Run dir: `experiments/raw/phase10/baseline_seed42/`

| Artifact | Bytes | Notes |
|---|---:|---|
| `update_records.jsonl` | 35,631,087 | 27164 per-update records (`log_interval_updates=1`) |
| `episode_summaries.jsonl` | 363,172 | 400 episode summaries |
| `eval_episode_records.jsonl` | 27,048 | 170 eval episode records |
| `target_sync_events.jsonl` | 14,730 | 55 actual sync events |
| `instrumentation_manifest.json` | 1,284 | config + sampling declaration |
| `train_summary.json` | 125,582 | summary + full history (shared + additive diagnostics) |
| `config_used.yaml` | 1,071 | effective config used |
| `checkpoints/best.pt` | 498,199 | best eval checkpoint |
| `checkpoints/best.pt.meta.json` | 2,753 | metadata sidecar |
| `checkpoints/episode_00100.pt` | 453,860 | periodic checkpoint |
| `checkpoints/episode_00100.pt.meta.json` | 2,715 | metadata sidecar |
| `checkpoints/episode_00200.pt` | 844,900 | periodic checkpoint |
| `checkpoints/episode_00200.pt.meta.json` | 2,715 | metadata sidecar |
| `checkpoints/episode_00300.pt` | 965,604 | periodic checkpoint |
| `checkpoints/episode_00300.pt.meta.json` | 2,716 | metadata sidecar |
| `checkpoints/episode_00400.pt` | 963,300 | final checkpoint |
| `checkpoints/episode_00400.pt.meta.json` | 2,717 | metadata sidecar |
| **Total (all files)** | **39,903,453** |  |

Instrumentation manifest confirms all required capture categories enabled.

### Diagnostic coverage sanity check (MEASURED)
- Update records: 27164 (matches implied optimizer updates `28163-999=27164`).
- Episode summaries: 400.
- Eval episode records: 170 (17 eval checkpoints × 10 episodes).
- Target sync events: 55 actual hard-sync events, steps 1000,1500,...,28000 (every 500 after warm-up). Missing expected step 500 because replay warm-up (`min_size=1000`) means `maybe_update_target()` was not yet called at env_step 500 in the original training loop; first update/sync opportunity occurred at env_step 1000. This is consistent with Phase 4/10A code path and does not indicate a missing logger event.
- No non-finite gradients detected (`grad_nonfinite_count=0`).
- Gradient clipping observed (measured): 15377/27164 updates clipped before clip (`56.61%`); post-clip norm capped at ~10.0.
- Replay buffer reached capacity at 10000 and then remained full; terminal fraction mean 0.0187, truncated fraction 0.0 across update snapshots.

## 8. Runtime and instrumentation overhead observations

- Phase 10C wall runtime: **48.598 s** for 400 episodes / 28163 env steps / 27164 updates, with full per-update + per-episode + sync + per-eval-episode JSONL logging enabled.
- Original Phase 4 runtime was **not recorded** in saved artifacts/reports, so a direct instrumentation overhead percentage cannot be computed from evidence.
- No instrumentation-disabled timed rerun was performed because Phase 10C allows exactly one baseline reproduction run.
- Phase 10B tests established observational diagnostics do not alter update math, do not mutate model/optimizer/replay state beyond the expected update/sample, and do not consume extra RNG draws (small controlled tests; not a runtime benchmark).
- Storage overhead of full-resolution diagnostics for this run: **~35.6 MB** `update_records.jsonl` out of **~39.9 MB** total run artifacts.

## 9. QA / tests (post-run)

Commands:
- `.venv/bin/python -m pytest -q` -> `85 passed in 1.73s` (summary line from `pytest` run; same suite as Phase 10B).
- `~/.local/bin/ruff check src tests scripts` -> `All checks passed!`

No source code changed during Phase 10C execution.

## 10. Verdicts

### Reproduction agreement (MEASURED)
- Effective learning config matches Phase 4 authoritative config exactly (all learning parameters identical; only output paths + instrumentation block differed).
- Phase 10C reproduced Phase 4 shared outcomes exactly: total steps 28163, best eval 275.2 (ep125), final eval 126.6 (ep400), final training reward 44.0, same episode/eval trajectories for all shared history fields (element-wise equal).
- Per-evaluation checkpoint means/stds and per-episode rewards/seeds are fully recorded in Phase 10C artifacts; shared aggregate eval values match original exactly.

### Reproduction discrepancy
- **No discrepancy** observed in shared/original metrics, config, or saved trajectory fields.
- Minor documentation-level refinement (not a run mismatch): Phase 10A estimated ~56 hard syncs by `steps//500`; actual measured sync events in this reproducing run are 55 (1000..28000). Step 500 was before warm-up/update calls, so no sync event occurred then. This is consistent with the unchanged training code.

### Unresolved findings (NOT causal)
- Instability pattern reproduced (peak 275.2 at ep125 -> 126.6 at ep400) but cause remains unresolved; diagnostics are observational only.
- No causal attribution performed (Phase 10D not started).
- Runtime overhead vs original unquantified (original runtime not recorded; no second timed run allowed).
- Per-update diagnostics are high-volume at full resolution (~35.6 MB); acceptable for this run but may need sampling for longer/multi-seed studies.
- Original Phase 4 per-episode eval rewards/seeds were not persisted; Phase 10C now provides them for this run only.

## 11. Failed / missing / incomplete artifacts

- No failed Phase 10C run artifacts detected.
- No missing required Phase 10C artifacts detected (`config_used.yaml`, `train_summary.json`, checkpoints + metadata, instrumentation manifest, update/episode/sync/eval JSONL files all present).
- Original Phase 4 artifacts remain present and unmodified.

## Stop condition
Phase 10C is complete. **STOP — no Phase 10D or subsequent phase started.** Await explicit authorization before Phase 10D.