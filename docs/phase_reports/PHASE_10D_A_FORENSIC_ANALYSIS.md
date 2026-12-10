# PHASE 10D-A REPORT — Forensic Training-Dynamics Analysis (read-only)

## Status
**COMPLETED (analysis of existing Phase 10C artifacts only; no new training, no rollouts, no Phase 10C modification)** — 2026-12-10

Workspace note: the session's bound working directory
(`~./`) was an empty
mirror directory created at session start. The actual project (all Phase 0–10C
artifacts, `.venv`, git dir) is at
`./`. All work below was done
there; the empty mirror was left untouched.

## 1. Executive summary

- The Phase 10C artifacts are integrity-complete (Section 2): every record in
  every JSONL has the full schema field set; hashes are recorded in
  `experiments/raw/phase10/analysis/artifact_integrity.json` and were
  re-verified unchanged after analysis.
- Performance deterioration is real on identical greedy-eval seeds:
  275.2 (ep 125) → 126.6 (ep 400), while epsilon-greedy *training* episode
  length rose (window means 24 → 71 → 82 → 117 steps). Training and greedy
  evaluation diverge after the peak.
- **Directional investigation (priority):** the visual "persistently left"
  observation is **not corroborated** by the only action/state evidence in the
  artifacts — the replay-buffer snapshots stored inside the checkpoints show
  balanced training actions at every snapshot (≈50/50) and, at episode 400, a
  shift toward **positive** (right-side) cart position/velocity/pole angle,
  not left. Greedy evaluation actions and per-step states were never logged,
  so the visual claim about the *greedy* policy remains unverified either way
  (Section 3).
- Post-peak, TD-error and gradient magnitudes escalate markedly relative to
  the learning stage and clipping becomes routine (0% → 90.1% of updates),
  with zero non-finite updates. Target-network distance does **not** diverge
  (syncs reset it to exactly 0 every 500 steps; pre-sync distance shrinks
  while parameter norm grows ~5×). Q-values stay well below the theoretical
  discounted bound (≈100).
- Hypotheses: H3 SUPPORTED (scoped to training/replay distribution),
  H5 SUPPORTED (descriptive, scoped), H6 NOT SUPPORTED, H1/H4/H7
  INCONCLUSIVE, H2 NOT TESTABLE WITH AVAILABLE EVIDENCE (Section 9).
  Support is descriptive association, not causation.

## 2. Artifact integrity and coverage

Source: `experiments/raw/phase10/baseline_seed42/` (read-only). Full detail:
`analysis/artifact_integrity.json` (sizes + SHA-256 per file).

| File | Bytes | Records | Coverage |
|---|---|---|---|
| `update_records.jsonl` | 35,631,087 | 27,164 | update_index 1–27164, env_step 1000–28163, episodes 47–400 |
| `episode_summaries.jsonl` | 363,172 | 400 | episodes 1–400 |
| `target_sync_events.jsonl` | 14,730 | 55 | env_step 1000–28000 |
| `eval_episode_records.jsonl` | 27,048 | 170 | 17 checkpoints × 10 episodes |
| `checkpoints/` | — | best (ep125) + ep100/200/300/400 | each with `.meta.json`, buffer included |

- Missing fields: **none** in any JSONL (every record carries the full union
  key set). NaNs occur only where expected: episode summaries for episodes
  1–46 have NaN loss/Q/TD/grad means (buffer below `min_size=1000`, zero
  updates); updates begin mid-episode 47 at env_step 1000.
- Evaluation uses the **identical seed set {10042…10051} at every checkpoint**
  (verified) — eval means are paired across time on the same initial states.
- `train_summary.json` headline values match the brief exactly: best eval
  275.2 @ ep125, final eval 126.6 @ ep400, final training episode reward 44,
  total env steps 28,163, parameters 17,410.
- Config (`config_used.yaml`, `instrumentation_manifest.json`): Phase 4
  learning config (γ=0.99, lr=1e-3, batch 64, hidden (128,128) ReLU,
  target hard-sync every 500 steps, clip 10.0, buffer 10,000/min 1,000,
  ε: 1.0→0.05 episode-decay/200) with instrumentation every update/episode.

## 3. Directional policy investigation

**Action semantics (verified, not assumed).** Project
`environment.ACTION_NAMES = {0: "push_left", 1: "push_right"}`, confirmed
against the installed Gymnasium 1.4.0 source
(`gymnasium/envs/classic_control/cartpole.py`):
`force = self.force_mag if action == 1 else -self.force_mag`.
So action 0 = −10 N (left), action 1 = +10 N (right).

### A. Available action evidence
No JSONL contains an action field (verified field-by-field):
`update_records` = scalar Q/TD/grad/buffer aggregates;
`episode_summaries` = per-episode aggregates + buffer fractions;
`eval_episode_records` = per-episode reward/length/seed only;
`target_sync_events` = parameter distances only.
Therefore **greedy evaluation action frequencies, final-policy action
frequencies, and best-checkpoint action frequencies are NOT RECOVERABLE**
from the logs. (They exist only implicitly in the checkpoint weights; a
rollout/probe would be a new computation — not performed here, recommended
in Section 11.)

One action record *does* exist inside the artifacts: each checkpoint embeds
its replay buffer, whose stored `actions` are the actions actually taken
during training (ε-greedy mixtures; ε = 0.56 @125 → 0.18 @400).
Snapshot composition (`analysis/checkpoint_buffer_snapshots.csv`):

| Checkpoint | Buffer window (env steps) | n | frac action 1 (right) |
|---|---|---|---|
| ep100 | 1–2185 | 2185 | 0.512 |
| best ep125 | 1–2876 | 2876 | 0.515 |
| ep200 | 1–8220 | 8220 | 0.503 |
| ep300 | 6465–16465 | 10000 | 0.508 |
| ep400 | 18163–28163 | 10000 | 0.528 |

Training-time action selection was balanced at every snapshot. If the
then-current greedy component had been persistently one-sided during the
ep18163–28163 window (ε≈0.26→0.18), the stored action-1 fraction would be
≈ε/2≈0.11 (all-left greedy) or ≈1−ε/2≈0.89 (all-right), not 0.528. This
contradicts an aggregate one-sided training policy, but it does **not** test
the greedy evaluation policy on eval initial states (ε=0, different state
distribution), nor per-state one-sidedness that cancels in aggregate.

### B. Q-value asymmetry
`Q(s,a0) − Q(s,a1)` is **not reconstructable**: `q_mean/q_std/q_min/q_max`
in `agent.update` are statistics of `Q(s, a_taken)` over the sampled batch
only; the target side logs only `max_a' Q_target(s',a')` aggregates
(`next_q_max_*`). No per-action Q, margin, or greedy-action field exists.
No asymmetry distribution is fabricated here.

### C. State distribution
No per-step states are logged. The only state evidence is the checkpoint
buffer snapshots (training transitions, windowed/cumulative — not greedy
eval trajectories):

| Snapshot | x mean (%>0) | ẋ mean (%>0) | θ mean (%>0) | θ̇ mean (%>0) |
|---|---|---|---|---|
| ep125 (best) | 0.000 (51%) | +0.016 (49%) | +0.006 (53%) | −0.007 (52%) |
| ep200 | −0.083 (50%) | −0.086 (45%) | −0.004 (49%) | −0.010 (50%) |
| ep300 | +0.048 (54%) | +0.127 (54%) | +0.021 (59%) | +0.032 (52%) |
| ep400 | **+0.530 (72%)** | **+0.575 (77%)** | **+0.055 (79%)** | +0.054 (54%) |

Late training transitions concentrate on the **right** side — opposite in
sign to the visual leftward observation. Windows differ (ep400 covers steps
18163–28163), so onset cannot be localized finer than between snapshot
windows. The visual report may concern a different checkpoint/seed/render
orientation; with available evidence it is **unverified and, for the
training distribution, contradicted in sign**.

### D. Temporal onset
See Section 8. Windows are the predefined episode ranges; onset below uses
the learning window (51–125) episode-mean range as a disclosed descriptive
reference (not a tuned abnormality threshold).

## 4. Q-value and TD-error analysis

Window means of per-update batch statistics (`analysis/window_summary.csv`):

| Window | n upd | Q(s,a_taken) mean | overall Q min–max | target mean | \|TD\| mean | TD mse (=loss) mean | TD extremes |
|---|---|---|---|---|---|---|---|
| 1–50 | 66 | 0.89 | −0.04 … 2.70 | 1.05 | 0.250 | 0.151 | −1.70 … 1.04 |
| 51–125 | 1811 | 2.39 | 0.29 … 4.92 | 2.39 | 0.092 | 0.045 | −2.46 … 1.46 |
| 126–200 | 5344 | 8.94 | −3.18 … 22.33 | 8.94 | 0.197 | 0.209 | −17.27 … 4.43 |
| 201–300 | 8245 | 22.42 | −5.53 … 36.99 | 22.38 | 0.377 | 1.473 | −30.77 … 7.33 |
| 301–400 | 11698 | 37.87 | −23.94 … 53.74 | 37.81 | 0.431 | 2.373 | −46.70 … 24.94 |

Measurements: Q and target means grow monotonically and track each other
closely (means within 0.05 late); all Q values remain below the theoretical
max discounted return for +1/step rewards (≈100; ≈99.4 over a 500-step
horizon) — no unbounded Q explosion in these aggregates. Loss/TD magnitudes
are U-shaped in mean (fall during warm-up learning, then rise ~50× from the
learning window to the final window) with widening extremes; loss medians
rise far less than means/p95 (final window median 0.345 vs p95 12.6), i.e.
late TD error is heavy-tailed rather than uniformly shifted. Signed TD mean
stays near 0 in every window (−0.053 final). Interpretation caution: TD/grad
scale mechanically grows as returns/episode lengths grow, so elevation alone
does not prove "instability" — but the *relative* change vs the learning
window and the clipping regime change (Section 5) are measured facts.

Eval timeline (`analysis/eval_timeline.csv`): 13.6, 13.6, 21.0, 9.0, 9.6,
**275.2 @125** (std 25.8, min 243 — a uniformly strong eval, not one lucky
episode), 150.4, 220.9, 229.1, 116.7, 104.8, 124.3, 187.3, 104.8, 90.1,
144.4, 126.6 (final std only 3.8, range 121–135 — uniformly mediocre).

## 5. Gradient analysis

| Window | pre-clip mean | pre-clip median | pre-clip p95 | pre-clip max | clipped frac | non-finite |
|---|---|---|---|---|---|---|
| 51–125 | 0.45 | 0.31 | 1.26 | 7.40 | 0.000 | 0 |
| 126–200 | 2.90 | 1.99 | 7.89 | 48.5 | 0.030 | 0 |
| 201–300 | 22.53 | 11.80 | 81.7 | 237.7 | 0.567 | 0 |
| 301–400 | 38.38 | 23.67 | 120.0 | 310.8 | **0.901** | 0 |

Post-clip norms are ≤10 by construction (clip threshold). Measurement: from
episode ~150 onward, routine updates exceed the clip threshold; by 301–400
nine of ten updates are rescaled. No non-finite gradients in 27,164 updates.
This is a regime change relative to the learning window (where the maximum
pre-clip norm over 1,811 updates was 7.4 < threshold).

## 6. Target-network analysis

55 hard syncs, spacing **exactly 500 env steps** in all 54 intervals;
`online_target_param_l2_after = 0.0` for every event (by construction of a
hard sync — a consistency check, not a finding). Pre-sync L2 distance:
range 0.107–4.277 overall; window means decline 3.43 (51–125) → 2.88 →
1.74 → 1.30 (301–400). Episode-end distances behave the same way (window
mean 2.40 → 0.76). Against a growing parameter norm (online-net L2 norm
15.1 @best → 72.2 @ep400, from `artifact_integrity.json`), the late pre-sync
distance (≈1.3) is ≈2% of parameter norm. Measurement: the online–target gap
is bounded, periodically reset, and *shrinking* in relative terms while
performance falls. No divergence signature in these records.

## 7. Replay-buffer analysis

- Fills to capacity (10,000) at env_step 10,000 (episode 225, update 9001);
  thereafter size/occupancy = 1.0, mean age saturates at 4999.5 steps,
  oldest age 9999.
- Terminal fraction falls from ≈0.046 (learning window) to 0.0082 (ep400
  snapshot in logs); truncated fraction is **0.0 everywhere** — no training
  episode reached 500 steps (maximum training length 374), so the
  terminated/truncated distinction never binds in this run.
- Reward mean/std are identically 1.0/0.0 in every record (Gymnasium
  CartPole-v1 here rewards +1 on every step including termination) — the
  buffer reward distribution carries no information beyond occupancy.
- Composition evidence is limited to the checkpoint snapshots (Section 3):
  actions balanced throughout; states shift right late; early transitions
  (pre-ep225) are progressively evicted after capacity is reached.
- Timing caution: greedy eval had already fallen at ep150 (150.4) and ep225
  (116.7) — capacity-filling (ep225) cannot explain the initial post-peak
  drop, though post-fill eviction/age effects remain possible contributors
  later. Correlation is not causation (Section 9, H7).

## 8. Temporal onset analysis

Descriptive first-exit from the learning-window (51–125) episode-mean range
(`analysis/onset_descriptive.csv`; reference ranges in that file):

| Signal | First episode outside learning range after 125 | Eval context |
|---|---|---|
| mean Q value | 129 | peak @125, next eval @150 = 150.4 |
| grad norm (pre-clip) | 130 | |
| terminal fraction (proxy: lengthening episodes) | 128 | |
| any gradient clipping in episode | 150 | eval @150 = 150.4 |
| mean loss | 159 | eval @175 = 220.9 (partial recovery) |
| \|TD error\| | 217 | eval @200 = 229.1, @225 = 116.7 |
| buffer reaches capacity | 225 (step 10000) | |

Reading (descriptive only): Q/gradient magnitudes leave the learning range
immediately after the peak (eps 128–130); clipping begins by ep150; the
steepest eval drop (229→117) coincides with the buffer filling and \|TD\|
exit (eps 217–225) but eval had already halved from peak by ep150. Training
episode length keeps rising through ep400 (final-window mean 117; final
episode itself only 44). No single onset explains the whole decline.

Descriptive episode-level Spearman associations (predeclared pairs,
`analysis/correlations_descriptive.csv`) are moderate post-peak
(e.g. grad-norm vs episode length ρ≈0.25) and confounded by the shared time
trend; they are reported for completeness and given no causal reading.

## 9. Hypothesis decision table

Exactly one status per hypothesis. SUPPORTED = predicted evidence observed
(association, not causation); thresholds were not tuned to results —
references are the predefined learning window.

| # | Hypothesis | Status | Basis (measured) |
|---|---|---|---|
| H1 | Action-selection bias / policy collapse | **INCONCLUSIVE** | Greedy actions never logged → greedy-policy collapse untestable from logs. Training-action snapshots contradict aggregate one-sidedness (frac. right 0.50–0.53 at all snapshots), so the simple training-level version is not supported; eval-policy variant unresolved. |
| H2 | Q-value asymmetry Q(s,a0)−Q(s,a1) | **NOT TESTABLE WITH AVAILABLE EVIDENCE** | Only Q(s,a_taken) batch aggregates and max-target aggregates logged; per-action Q/margin absent. |
| H3 | State-distribution drift toward one side | **SUPPORTED** (scoped: training/replay transitions) | Checkpoint snapshots: ep400 window x̄=+0.53 (72% >0), ẋ̄=+0.58, θ̄=+0.055 (79% >0) vs ≈0 at ep125/200. Greedy-eval state distribution unmeasured; onset only window-localized. Sign is rightward, opposite the visual claim. |
| H4 | Catastrophic forgetting of corrective behavior | **INCONCLUSIVE** | Outcome-level loss on identical eval seeds is measured (275.2→126.6), but no fixed probe states / per-state corrective-action retention was recorded; forgetting vs other expression failures cannot be separated. |
| H5 | TD-error / gradient instability | **SUPPORTED** (descriptive, scoped) | vs learning window: \|TD\| mean 0.092→0.431, loss p95 0.12→12.6, pre-clip grad median 0.31→23.7, clipping 0%→90.1%, extremes widen greatly; zero non-finite. Causal role in eval decline not established (Q-scale/length confounds). |
| H6 | Online–target network divergence | **NOT SUPPORTED** | 55 syncs @ exactly 500 steps, after-distance 0; pre-sync L2 window means decline 3.43→1.30 while parameter norm grows 15→72; Q < theoretical bound. |
| H7 | Replay-buffer distribution / transition-age effects | **INCONCLUSIVE** | Age saturates and terminal fraction falls as buffer fills (ep225) and composition shifts (H3) — coincident with late degradation — but decline began by ep150, before filling; confounded with lengthening episodes. |

## 10. Evidence limitations

1. No actions, states, or per-action Q in any JSONL → H1 (greedy), H2
   untestable; H4 lacks probe states.
2. `q_*` are Q(s,a_taken) batch aggregates over replay samples — a
   buffer-distribution-weighted quantity that drifts as the buffer drifts;
   not a fixed-state probe.
3. Checkpoint buffer snapshots are windowed (cumulative pre-fill; last-10k
   post-fill), mixing behaviors across hundreds of episodes; only 5 snapshots.
4. Single seed (42), single run: between-seed variance unmeasurable here;
   the ep125 peak is one eval checkpoint (though uniformly strong across its
   10 episodes and on fixed seeds).
5. Training (ε-greedy) and evaluation (greedy) metrics are entangled in time
   via ε decay, episode lengthening, Q growth, and buffer filling — all
   post-peak changes are mutually confounded. Nothing here identifies a cause.
6. Visual leftward-motion observation: no corresponding recording/log in the
   artifacts; cannot be verified or refuted for the greedy policy from 10C data.

## 11. Recommended next experiments (each needs separate authorization)

1. **Non-invasive directional instrumentation before any new training run**
   (highest priority; unblocks H1/H2/H3/H4): log per-step chosen action with
   train/eval + exploratory/greedy flags, greedy action, Q(s,0), Q(s,1),
   margin, and observation (or compact state summaries) during training and
   evaluation. Rationale: 10C proves the current schema cannot answer the
   directional question.
2. **Read-only checkpoint probe (existing best vs final weights):** evaluate
   Q-margin and greedy action on a fixed grid of probe states (and fixed-seed
   greedy rollouts recording actions/states) for ep125 vs ep400 checkpoints.
   Rationale: directly tests H2/H4/H1-greedy using existing artifacts without
   new training; new computation on old weights, so still needs authorization.
3. **Orthogonal-vs-default controlled comparison** as prepared in Phase 10D-B
   (3 seeds × 2 groups, only initialization differs). Rationale: tests the
   initialization hypothesis in isolation; says nothing about LR annealing
   or the directional mechanism by itself.
4. **Multi-seed instrumented baseline replicates** (same 10C config, seeds
   123/456). Rationale: establishes whether the post-peak pattern (peak
   timing, clipping onset, rightward buffer drift) is systematic or seed-42
   idiosyncratic before attributing mechanism.
5. Explicitly **not yet**: LR annealing or replay/epsilon/target-schedule
   changes — each would confound the unresolved diagnosis above.

## Derived files
`experiments/raw/phase10/analysis/`: `run_forensic_analysis.py` (regenerates
everything below read-only), `artifact_integrity.json`, `window_summary.csv`,
`eval_timeline.csv`, `target_sync_summary.csv`, `onset_descriptive.csv`,
`correlations_descriptive.csv`, `checkpoint_buffer_snapshots.csv`.
Phase 10C artifacts were re-hashed after analysis: unchanged.
