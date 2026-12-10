# PHASE 10A REPORT — Forensic Audit of Existing Evidence (Read-Only)

## Status
**COMPLETED (READ-ONLY AUDIT)** — 2026-12-10

## Scope / constraints honored
- No source code modified.
- No training/evaluation experiments launched.
- No existing artifacts overwritten (original `experiments/raw/phase4_training/*`, `checkpoints/phase4/*`, Phase 7 raw results, phase reports untouched).
- All findings below are grounded in inspected artifacts/code.

## 1. Artifact inventory (inspected)

### Reports / status
- `PROJECT_STATUS.md` (Phase 0–9 complete; Phase 7/9 marked completed with limitations).
- `reports/phase_reports/PHASE_04_REPORT.md` (training pipeline + 400-ep run).
- `reports/phase_reports/PHASE_05_REPORT.md` (checkpointing).
- `reports/phase_reports/PHASE_07_REPORT.md` (sweep + architecture comparison).
- `reports/phase_reports/PHASE_09_REPORT.md` (final QA/integration).
- `reports/final_report/FINAL_REPORT.md` / `.pdf` present.

### Original Phase 4 training artifacts
- `experiments/raw/phase4_training/config_used.yaml`
- `experiments/raw/phase4_training/train_summary.json` (41,538 bytes; history keys: `episode, episode_reward, episode_length, epsilon, mean_loss, eval_mean_reward, eval_std_reward, eval_episode, global_step`; 400 episodes, 17 eval points).
- `checkpoints/phase4/best.pt` (+ `.meta.json`) — saved episode 125.
- `checkpoints/phase4/episode_00100.pt`, `episode_00200.pt`, `episode_00300.pt`, `episode_00400.pt` (+ meta sidecars).

### Phase 7 artifacts
- Sweep root: `experiments/raw/phase7_sweep/20261210_163410/` (21 run dirs + `sweep_results.json`, manifest/partial).
- Architecture comparison root: `experiments/raw/phase7_arch_comparison/20261210_163842/` (9 run dirs + `architecture_comparison.json`).
- Per-run files inspected: `config.yaml`, `result.json`, `train_summary.json`, `checkpoints/best.pt` (selected runs).

### Code inspected (read-only)
- `src/cartpole_dqn/trainer.py` (training loop, logging, eval cadence, checkpointing).
- `src/cartpole_dqn/agent.py` (epsilon schedule, action selection, Bellman target, update, target sync, returned metrics).
- `src/cartpole_dqn/evaluation.py` (eval env/seeding/greedy policy).
- `src/cartpole_dqn/replay_buffer.py` (capacity, push/sample, state_dict).
- `src/cartpole_dqn/experiments.py` (sweep/comparison config propagation, aggregation).
- `configs/base.yaml`, `configs/sweep.yaml`.

## 2. Original experiment reconstruction (Phase 4, seed 42)

### 2.1 Configuration (VERIFIED from `config_used.yaml` / checkpoint meta)
| Parameter | Value |
|---|---|
| env_id | CartPole-v1 |
| seed | 42 |
| episodes | 400 |
| max_steps_per_episode | 500 |
| gamma | 0.99 |
| learning_rate | 0.001 |
| batch_size | 64 |
| hidden_dims | [128, 128] |
| target_update_steps | 500 (hard sync; `tau=null`) |
| max_grad_norm | 10.0 |
| replay capacity / min_size | 10000 / 1000 |
| epsilon_start/end/decay_steps/mode | 1.0 / 0.05 / 200 / episode |
| eval_every_episodes / eval_episodes | 25 / 10 |
| device | cpu |

### 2.2 Timeline (MEASURED from `train_summary.json`)

| Episode | Epsilon | Train reward | Train length | Mean loss | Global env steps | Implied optimizer updates (`max(0,steps-999)`) | Hard target syncs (`steps//500`) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.995262 | 56 | 56 | NaN (warm-up) | 56 | 0 | 0 |
| 25 | 0.888372 | 11 | 11 | NaN | 560 | 0 | 1 |
| 46 | 0.795496* | 21 | 21 | NaN | 987 | 0 | 1 |
| 47 | 0.791466* | 16 | 16 | 0.945207 | 1003 | 4 | 2 |
| 50 | 0.789861 | 25 | 25 | 0.008180 | 1065 | 66 | 2 |
| 75 | 0.702925 | 30 | 30 | 0.032937 | 1609 | 610 | 3 |
| 100 | 0.626204 | 41 | 41 | 0.064944 | 2185 | 1186 | 4 |
| 125 | 0.558498 | 32 | 32 | 0.053727 | 2876 | 1877 | 5 |
| 150 | 0.498748 | 117 | 117 | 0.129717 | 4033 | 3034 | 8 |
| 175 | 0.446019 | 149 | 149 | 0.182850 | 5916 | 4917 | 11 |
| 200 | 0.399485 | 155 | 155 | 0.416190 | 8220 | 7221 | 16 |
| 300 | 0.261974 | 101 | 101 | 2.631221 | 16465 | 15466 | 32 |
| 400 | 0.178569 | 44 | 44 | 1.977815 | 28163 | 27164 | 56 |

\*Episodes 46/47 epsilon shown by formula context; exact per-episode epsilon values are in saved history (not separately listed here except key points).

**Evaluation trajectory (MEASURED, 10-episode greedy eval, separate env):**

| Eval episode | Mean reward | Std |
|---:|---:|---:|
| 1 | 13.6 | 3.64 |
| 25 | 13.6 | 3.64 |
| 50 | 21.0 | 4.31 |
| 75 | 9.0 | 0.77 |
| 100 | 9.6 | 0.66 |
| 125 | **275.2** | 25.83 |
| 150 | 150.4 | 24.29 |
| 175 | 220.9 | 35.63 |
| 200 | 229.1 | 97.75 |
| 225 | 116.7 | 2.45 |
| 250 | 104.8 | 2.60 |
| 275 | 124.3 | 12.31 |
| 300 | 187.3 | 27.25 |
| 325 | 104.8 | 3.79 |
| 350 | 90.1 | 3.70 |
| 375 | 144.4 | 5.06 |
| 400 | 126.6 | 3.83 |

**Best checkpoint (VERIFIED):** `checkpoints/phase4/best.pt` / `.meta.json` saved at episode 125, global_step 2876, epsilon 0.5584983570930407, `best_eval_mean_reward=275.2`. Checkpoint contains optimizer state, replay buffer (`capacity=10000,size=2876,pos=2876`), RNG states, training history up to episode 125.

**Best-checkpoint re-evaluation (MEASURED, recorded in Phase 4 report):** 20 greedy episodes, base_seed=2000, mean 295.05, std 67.78, min 226, max 500. (Also reproducible by CLI smoke in Phase 9 with 5 episodes / different seed giving mean 281.4; different eval sample.)

## 3. Verified observations

### O1 — Performance peak then degradation is real in logged eval data (VERIFIED/MEASURED)
- Eval mean rises from ~9–21 (ep 1–100) to 275.2 (ep 125), then falls/oscillates to 126.6 (ep 400).
- Final eval (126.6) is far below peak (275.2) and below mid-run evals (220.9, 229.1) but still above random baseline (29.2).

### O2 — Epsilon schedule behaved as configured (VERIFIED/MEASURED)
- Formula in code: `epsilon_end + (epsilon_start-epsilon_end)*exp(-t/epsilon_decay_steps)`, `t=episode` by default.
- Saved values match: ep1 0.995262, ep125 0.558498, ep200 0.399485, ep400 0.178569. Epsilon was still high at peak (0.558 at ep125), not collapsed to near-greedy.

### O3 — Training reward trend differs from eval trend (MEASURED)
- Mean training reward (episodes 1–125): 23.01; median 20.0.
- Mean training reward (episodes 126–400): 91.95; median 102.0.
- Training reward improved substantially after episode 125 while eval reward degraded on average (eval mean before ep125 = 13.36; at/after ep125 = 156.22, but with large decline from peak to end). This is consistent with training policy becoming less random (epsilon decaying) while greedy evaluation policy quality did not stably improve.

### O4 — Warm-up completed late relative to early episodes (VERIFIED/MEASURED)
- `min_size=1000`; first non-NaN mean loss at episode 47, global_step 1003 (loss 0.945207). Episodes 1–46 had NaN mean loss (no updates; buffer < 1000).
- Implied optimizer updates by end: `total_env_steps - 999 = 27164` (consistent with checkpoint at ep125: 2876-999 = 1877 updates recorded).

### O5 — Target network hard-updated every 500 env steps (VERIFIED by code/config)
- `DQNAgent.maybe_update_target()` performs hard sync when `target_update_steps > 0 and env_step % target_update_steps == 0` (and no tau).
- At peak (ep125, step 2876) ~5 hard syncs had occurred; by end (step 28163) ~56 syncs. No evidence of target-update bug in code path.

### O6 — Evaluation protocol was greedy and separated (VERIFIED by code)
- `trainer.py` calls `evaluate_agent(..., epsilon=0.0, base_seed=10_000 + seed, ...)`.
- `evaluate_agent()` creates a fresh env per episode, resets with deterministic seed (`base_seed + i` unless explicit list), uses `greedy=(epsilon==0.0)`, no optimizer updates, no replay mutation.
- Evaluation is **not** fully isolated from global RNG side effects in process order (it uses fresh envs but agent selection uses agent RNG only when non-greedy; greedy path does not consume agent RNG). This is minor but real.

### O7 — Replay buffer state at peak was small/unfilled (VERIFIED)
- Best checkpoint replay buffer: `capacity=10000, size=2876, pos=2876` (linear fill, not wrapped). All rewards 1.0; `terminated` fraction 0.04346; `truncated` fraction 0.0; actions {0,1} present.
- By end of full run, buffer was full (`global_step 28163 >= 10000`); first step >=10000 around episode 225 (global_step 10117).

### O8 — Buffer-size 10k vs 50k anomaly explained by budget, not by ignored config (VERIFIED/MEASURED)
Phase 7 compared `baseline_lr1e-3_hd128_buf10000` vs `lr1e-3_hd128_buf50000` (same seeds 42/123/456, 200 episodes).

Per-seed evidence:
| Seed | cap=10000 total steps | cap=50000 total steps | History hash identical? | Final/Best identical? |
|---:|---:|---:|---:|---:|
| 42 | 8220 | 8220 | Yes (`0f627442...`) | 229.1 / 275.2 |
| 123 | 9171 | 9171 | Yes (`fb6eea5...`) | 233.7 / 233.7 |
| 456 | 9430 | 9430 | Yes (`c20ac9d...`) | 136.6 / 348.5 |

Config evidence:
- `config.yaml` differs only in replay buffer capacity (`10000` vs `50000`, min_size 1000 in both). **Config propagation worked.**
- Per-run checkpoints confirm actual buffer objects: 10k run best checkpoint has `rb capacity 10000, size 2876, pos 2876`; 50k run has `rb capacity 50000, size 2876, pos 2876`.

Causal explanation (SUPPORTED by evidence): both runs never reached 10,000 transitions (max 9430 steps in 200 episodes), so capacity >9430 was never exercised. With identical seeds/configs and identical effective sampling domain (`size < min(capacity,...)` same), trajectories were identical. This is a budget/design limitation, not proof the buffer parameter is ignored.

### O9 — Phase 7 per-seed variability is large (MEASURED)
Examples (200-episode runs):
- Baseline lr=1e-3/hd128/buf10000: best/final by seed = 275.2/229.1 (42), 233.7/233.7 (123), 348.5/136.6 (456).
- lr=1e-4/hd128/buf10000: 220.5/215.4 (42), 398.1/398.1 (123), 313.2/313.2 (456) — no degradation in these short runs, but still variable.
- lr=1e-3/hd128/buf1000: 198.1/111.0 (42), 333.9/251.7 (123), 500.0/500.0 (456) — extreme variance.
- lr=1e-2/hd128/buf10000: 171.4/80.3 (42), 49.1/48.7 (123), 95.2/95.2 (456) — consistently poor/unstable.

### O10 — Evidence-integrity issue in Phase 4 report text (VERIFIED)
`reports/phase_reports/PHASE_04_REPORT.md` contains stale text at lines 153 and 171: "re-evaluated best checkpoint averaged 143.3..." / "(143.3 vs 29.2)" while the same report earlier correctly records 295.05 ± 67.78 (min 226, max 500) and the actual re-eval command output in this session confirmed 295.05. This is a documentation inconsistency (stale value not updated after a later re-eval). It does not affect saved JSON/checkpoint artifacts.

## 4. Missing evidence (blocks causal attribution)

| Missing metric / evidence | Why needed | Availability |
|---|---|---|
| Per-update Q-value distributions (online selected Q, target Q, max next Q) over time | Diagnose Q-value explosion/overestimation/drift | **NOT AVAILABLE** (only episode-mean loss logged; agent returns `q_mean/q_max/target_mean/td_error_abs_mean` per update but trainer discards them) |
| Per-update TD error distribution (abs mean/std/quantiles) | Diagnose loss spikes / noisy targets | **NOT AVAILABLE** in artifacts (not logged) |
| Gradient norm before/after clipping; clip-hit frequency | Diagnose exploding/vanishing/clipped updates | **NOT AVAILABLE** (`grad_norm` computed but discarded) |
| Target-network sync events / online-target parameter distance | Diagnose harmful hard-sync shocks | **NOT AVAILABLE** (can be inferred only approximately from steps) |
| Replay buffer occupancy/composition over time | Diagnose stale/off-policy mix, terminal fraction drift | **NOT AVAILABLE** as time series (only checkpoint snapshots) |
| Action distribution / policy entropy proxy | Diagnose premature exploitation/policy collapse | **NOT AVAILABLE** |
| Per-evaluation episode rewards in saved summary | Diagnose eval variance (only mean/std saved) | **NOT AVAILABLE** in `train_summary.json` (EvalResult had per-episode but not persisted by trainer) |
| Eval seed list actually used | Needed for exact reproducibility audit | Partially inferable from code (`base_seed+ i`) but not logged |
| Multiple seeds for original 400-ep run | Distinguish stochastic fluke from systematic instability | **NOT AVAILABLE** (only seed 42) |
| Optimizer state / gradient moments trajectory | Diagnose Adam instability | **NOT AVAILABLE** (only in checkpoints, not logged over time) |
| Post-episode-125 checkpoint snapshots between 125 and 400 except 200/300/400 | Finer-grained forensic replay | Partially available (100/200/300/400 checkpoints exist; no 125-200 dense snapshots) |

## 5. Potential implementation issues (observations, not confirmed causes)

| ID | Observation | Evidence | Risk |
|---|---|---|---|
| P1 | Trainer discards rich per-update diagnostics (`q_mean`, `q_max`, `target_mean`, `td_error_abs_mean`, `grad_norm`) returned by `agent.update()` | `trainer.py` appends only `metrics["loss"]` | High for diagnosability; no algorithmic effect |
| P2 | No per-episode eval reward list persisted; only mean/std | `trainer.py` stores `eval_result.mean_reward/std_reward` only | Medium for auditability |
| P3 | Epsilon is computed from episode index (`t=episode`) while target updates are per env step; warm-up consumes early steps without updates but epsilon still decays by episode | Code + config (`epsilon_decay_mode=episode`) | Medium: exploration decays regardless of learning progress; at ep125 epsilon still 0.558 (not obviously over-decayed) |
| P4 | Hard target sync at fixed env-step multiples can create abrupt target shifts | `agent.maybe_update_target()` | Plausible contributor; unmeasured |
| P5 | Evaluation runs during training use `base_seed=10000+seed` fixed per eval call pattern (episodes get base_seed+i) — deterministic but same eval seeds every eval point; this is acceptable but means eval estimates are correlated across checkpoints | `evaluation.py` / `trainer.py` | Low-medium; may amplify apparent oscillation |
| P6 | `train_dqn()` always resets global RNG/model from config seed and runs from scratch; no resume path in trainer (checkpoint supports load) | `trainer.py` | Low (design limitation) |
| P7 | Phase 4 report contains stale re-eval number (143.3) conflicting with correct 295.05 value in same report | Report lines 153/171 | Evidence-integrity/documentation defect |
| P8 | Phase 7 "buffer 10k vs 50k identical" was interpreted in report as "buffer size only affects replay sampling once filled..." which is directionally right but incomplete; key fact is runs never reached 10k steps | Phase 7 report / raw data | Interpretation gap (not code bug) |
| P9 | No moving-window/best-by-multiple-evals policy selection; "best" is single eval-point snapshot (10 episodes) | Trainer saves best on one eval mean | Medium: noisy checkpoint selection |

No confirmed algorithmic bug was found in Bellman target masking, terminated/truncated handling, target-network gradient disabling, or eval/train separation from this read-only audit.

## 6. Hypotheses for Phase 10B+ (to test, not accepted)

| ID | Hypothesis | Why plausible from evidence | Evidence needed | Initial status |
|---|---|---|---|---|
| H1 | Learning rate 1e-3 causes unstable post-peak updates (Q/target drift or catastrophic forgetting) under this config | lr=1e-2 clearly bad in Phase 7; lr=1e-4 better final mean in 200-ep runs; original run degraded after peak | Q-value/target/grad-norm/loss dynamics over time; controlled lr comparison with same seeds/budget | **INCONCLUSIVE** (preliminary signal only) |
| H2 | Hard target sync every 500 steps causes periodic target shocks harming stability | Hard sync is abrupt; 56 syncs over run; no sync-time metrics | Sync-event-aligned metric traces; compare hard intervals / soft tau | **INCONCLUSIVE** |
| H3 | Replay distribution shifts (more long-episode/on-policy-like recent transitions after buffer fills) destabilize learning | Buffer fills around ep225; degradation continues after 200; no transition-age/diversity metrics | Buffer age/terminal/truncation/reward distribution over time; sampling stats | **INCONCLUSIVE** |
| H4 | Epsilon decay schedule interacts poorly with learning dynamics (too much/too little exploration at wrong times) | Epsilon still 0.558 at peak but 0.18 at end; training reward rose while eval fell | Controlled epsilon-schedule experiments; action-diversity metrics | **INCONCLUSIVE** |
| H5 | Degradation is largely seed/evaluation-variance (selection of lucky eval snapshot) rather than systematic algorithm failure | Best checkpoint re-eval mean 295.05 ± 67.78 (wide); Phase 7 shows large seed spread; best chosen by single 10-ep eval | Multi-seed 400-ep reruns with identical config; per-seed peak/final distributions | **INCONCLUSIVE** |
| H6 | Q-value overestimation/drift (classic DQN issue) accumulates after early learning | Mean loss grows from ~0.05 (ep100-125) to 2.63 (ep300) while eval worsens; but loss scale alone is not diagnostic | Logged selected Q, target Q, TD error stats, max Q | **NOT TESTED / NOT AVAILABLE** |
| H7 | Evaluation noise/selection bias inflated peak at ep125 | Single 10-ep eval at peak (275.2) vs 20-ep re-eval later (295.05 mean but high std 67.78); adjacent evals 150.4/220.9 | More frequent eval or larger eval episodes; per-episode eval rewards | **INCONCLUSIVE** |

## 7. Audit answers to Phase 10A required questions

1. **What happened before/after episode 125?** — Before: low eval (<=21), warm-up completed near ep47, learning began. At 125: best eval 275.2 (10 eps), epsilon 0.558, 2876 steps, 1877 updates. After: training reward rose (mean 91.95 post-125) but eval fell/oscillated to 126.6 by ep400; loss increased substantially. **MEASURED**.
2. **Did epsilon decrease as expected?** — Yes; matches configured exponential episode-based schedule. **VERIFIED**.
3. **Did training reward change consistently with evaluation reward?** — No. Training reward improved post-125 while eval degraded overall. **MEASURED**.
4. **Was evaluation policy truly greedy?** — Yes (`epsilon=0.0`, `greedy=True` path). **VERIFIED**.
5. **Were evaluation seeds/env initialization controlled?** — Yes, deterministic per eval episode via `base_seed=10000+seed + i` and fresh env/reset per episode. Same scheme reused each eval point. **VERIFIED**.
6. **How frequently was target network updated?** — Hard sync every 500 env steps (`step % 500 == 0`), ~56 syncs total over 28163 steps. **VERIFIED**.
7. **How many optimizer updates occurred?** — 27,164 implied total (28163-999); checkpoint confirms 1877 at step 2876. **MEASURED**.
8. **Was replay-buffer warm-up completed?** — Yes, at ~episode 47 / step 1003. **MEASURED**.
9. **Did buffer contain sufficiently diverse transitions?** — At peak: 2876 transitions, all rewards 1.0, 4.35% terminal, 0% truncated, both actions present. "Sufficiently diverse" cannot be concluded from saved aggregates alone (no state-space coverage metric). **INCONCLUSIVE**.
10. **Were any training metrics missing that prevent causal analysis?** — Yes: Q/target distributions, TD-error distributions, grad norms, sync events, buffer composition over time, per-eval episode rewards, multi-seed 400-ep runs. **VERIFIED**.

## 8. Recommended next action (Phase 10B, instrumentation only)

Add logging (without changing learning math) for per-episode or per-eval-window aggregates of: selected Q mean/std/min/max, target Q mean/std, TD error abs mean/std, loss, grad norm before/after clip, clip fraction, replay size/age/terminal/truncated fractions, target-sync count, update count, epsilon, eval per-episode rewards. Add tests for metric schema and backward-compat checkpoint loading. Do **not** tune hyperparameters before instrumented baseline reproduction (Phase 10C).

## 9. Acceptance criteria

- [x] Complete repository/artifact/code inspection performed (read-only). **VERIFIED**
- [x] Original Phase 4 run reconstructed from saved artifacts. **MEASURED**
- [x] Phase 7 buffer-size anomaly investigated with concrete evidence. **VERIFIED/MEASURED**
- [x] Missing evidence enumerated. **VERIFIED**
- [x] Hypotheses recorded as hypotheses (not causes). **VERIFIED**
- [x] No source code modified; no new training experiments launched. **VERIFIED**

## Final phase status
**COMPLETED (READ-ONLY FORENSIC AUDIT)** — ready for Phase 10B instrumentation design/implementation.
