# PHASE 11 COMBINED REPORT — Controlled Algorithm Comparisons + Extended Training

**Coordinator synthesis.** All numbers below are **measured** from saved artifacts; **inferences** are marked. No hyperparameters were tuned; no test-set tuning; no single-seed claims; no shortened protocols; no silently reduced budgets; no combinations of unevaluated interventions. No earlier-phase artifacts were modified (hash snapshot verification). No commits. No GPU used (torch CPU-only; device cpu).

**Tracks:**
- **Track A** `experiments/raw/phase11/PHASE_11_REPORT.md` — arms B0–B3, 4 arms × 5 seeds `{42,123,456,789,2026}` × 100,000 steps; only declared per-arm change; verified; **runs B0_*..B3_***; B0 vs B1/B2/B3 paired.
- **Track B** `experiments/raw/phase11_extended/PHASE_11_EXTENDED_REPORT.md` — arm **B1ext**, seeds `{42,123,456}` (initial 3; expansion rule evaluated, not triggered), 100k steps, linear step epsilon 1.0→0.1@20k hold 0.1; only budget + epsilon schedule (+evaluation schedule); independently verified (`B2_VERIFICATION.md`).
- **Reference (untouched):** Phase 10C instrumented baseline seed42 (400 episodes / 28,163 env steps; final 126.6; best evaluation 275.2 @ ep125); Phase 4 checkpoints/results; Track A B0 restricted.

**Protocol common to Track A/B (and B0 references within each track):** CartPole-v1; `[x,ẋ,θ,θ̇]`; reward +1/step; 500-step truncation; action0=push_left,1=push_right; terminated-only bootstrap; `QNetwork[128,128]` ReLU output2 17,410 params; Adam lr1e-3; batch64; γ0.99; replay 10k/min1k; hard target sync 500; clip10; eval ε=0.0; eval seeds 100000..100099; evaluation every 10k ×100 greedy episodes; per-episode rewards+lengths; `best.pt` by validation checkpoint mean; `final.pt`. Track A epsilon: Phase 10C episode-exponential 1.0→0.05/200. Track B epsilon: linear-step 1.0→0.1@20k hold 0.1. Track A uses episode reset seed=seed+episode; env/buffer/agent seeded per training seed.

---

# PART A — Controlled Algorithm Comparisons (Phase 11 B0–B3)

## A.1 Per-seed results (FINAL checkpoint; BEST validation checkpoint shown separately; measured)

### B0 — original baseline (default init, standard max-Q target, hard sync 500)
| Seed | Final mean | Final success | Best mean | Best @step | Last3 | Final median | Final std | Wall s |
|---|---|---|---|---|---|---|---|---|
| 42 | 500.00 | 1.000 | 500.00 | 50000 | 378.62 | 500.0 | 0.00 | 173 |
| 123 | 500.00 | 1.000 | 500.00 | 30000 | 239.36 | 500.0 | 0.00 | 185 |
| 456 | 500.00 | 1.000 | 500.00 | 40000 | 265.67 | 500.0 | 0.00 | 179 |
| 789 | 500.00 | 1.000 | 500.00 | 60000 | 483.57 | 500.0 | 0.00 | 169 |
| 2026 | 97.66 | 0.000 | 500.00 | 30000 | 159.02 | 98.0 | 2.04 | 190 |

### B1 — Orthogonal initialization only
| Seed | Final | Success | Best | Best@ | Last3 | Median | Std | Wall |
|---|---|---|---|---|---|---|---|---|
| 42 | 500.00 | 1.000 | 500.00 | 60000 | 500.00 | 500.0 | 0.00 | 471 |
| 123 | 187.44 | 0.000 | 500.00 | 50000 | 274.86 | 187.5 | 8.11 | 194 |
| 456 | 500.00 | 1.000 | 500.00 | 50000 | 500.00 | 500.0 | 0.00 | 189 |
| 789 | 117.49 | 0.000 | 500.00 | 50000 | 372.50 | 117.0 | 3.07 | 197 |
| 2026 | 500.00 | 1.000 | 500.00 | 60000 | 404.75 | 500.0 | 0.00 | 156 |

### B2 — Double DQN only
| Seed | Final | Success | Best | Best@ | Last3 | Median | Std | Wall |
|---|---|---|---|---|---|---|---|---|
| 42 | 500.00 | 1.000 | 500.00 | 80000 | 500.00 | 500.0 | 0.00 | 192 |
| 123 | 269.88 | 0.470 | 500.00 | 60000 | 332.07 | 74.0 | 216.73 | 167 |
| 456 | 500.00 | 1.000 | 500.00 | 40000 | 476.68 | 500.0 | 0.00 | 229 |
| 789 | 99.24 | 0.000 | 500.00 | 50000 | 220.69 | 99.0 | 2.36 | 262 |
| 2026 | 103.69 | 0.000 | 500.00 | 70000 | 363.69 | 103.5 | 2.74 | 177 |

### B3 — Soft target updates only (Polyak τ=0.005, every step; no hard sync)
| Seed | Final | Success | Best | Best@ | Last3 | Median | Std | Wall |
|---|---|---|---|---|---|---|---|---|
| 42 | 157.34 | 0.000 | 500.00 | 30000 | 385.78 | 154.0 | 9.60 | 180 |
| 123 | 500.00 | 1.000 | 500.00 | 100000 | 299.90 | 500.0 | 0.00 | 175 |
| 456 | 210.38 | 0.000 | 500.00 | 30000 | 324.00 | 210.0 | 8.91 | 177 |
| 789 | 500.00 | 1.000 | 500.00 | 40000 | 321.85 | 500.0 | 0.00 | 166 |
| 2026 | 92.16 | 0.000 | 500.00 | 60000 | 231.49 | 92.0 | 2.28 | 193 |

## A.2 Aggregate (n=5 seeds; mean ± std across seeds; measured)

| Arm | Final mean | Final success | Best mean | Last3 mean | Performance retention final/best | Wall s |
|---|---|---|---|---|---|---|
| B0 | 419.53 ± 179.93 | 0.800 ± 0.447 | 500.00 ± 0.000 | 305.25 ± 126.96 | 0.839 ± 0.360 | 179.3 ± 8.7 |
| B1 | 360.99 ± 191.95 | 0.600 ± 0.548 | 500.00 ± 0.000 | 410.42 ± 94.73 | 0.722 ± 0.384 | 241.1 ± 129.4 |
| B2 | 294.56 ± 199.75 | 0.494 ± 0.500 | 500.00 ± 0.000 | 378.62 ± 113.67 | 0.589 ± 0.400 | 205.5 ± 39.5 |
| B3 | 291.98 ± 194.46 | 0.400 ± 0.490 | 500.00 ± 0.000 | 312.60 ± 55.48 | 0.584 ± 0.389 | 178.2 ± 9.9 |

**Paired per-seed Δ vs B0 (FINAL; same seeds; strictly better counts):**
- B1: Δmean −58.5 ± 311.7; **1/5 better**; diffs [0.0,−312.6,0.0,−382.5,+402.3]; best-paired 0/5.
- B2: Δmean −125.0 ± 184.1; **1/5 better**; diffs [0.0,−230.1,0.0,−400.8,+6.0]; best-paired 0/5.
- B3: Δmean −127.6 ± 173.2; **0/5 better**; diffs [−342.7,0.0,−289.6,0.0,−5.5]; best-paired 0/5.

**Success rate detail:** B0 4/5 perfectly solved; B1 3/5; B2 2/5; B3 2/5. B0 seed2026 collapsed after 30k; other arms trade which seeds are perfectly solved, no arm solves 2026 final + retains others simultaneously. No arm beats B0 on `best`. B1's `last3` mean exceeds B0 but **final checkpoint** does not; `final` is the primary metric.

**Learning curves** `experiments/raw/phase11/analysis/learning_curves_std.png`, `learning_curves_paired_diff.png`; checkpoint spacing 10k; mean ± across-seed std; paired diffs. Canonical per-seed `analysis/per_seed_results.csv`; aggregates `analysis/aggregate_results.json`; paired `analysis/paired_vs_baseline.json`.

## A.3 Best intervention in Part A

**None supported.** B0 is strongest; no intervention improves reliably. B1 slightly improves `last3` aggregate but hurts `final`; B2/B3 reduce paired final reward; no arm reduces across-seed variance or improves best checkpoint; B0 remains recommended. Because B0 itself has across-seed instability (1 collapsed seed + oscillation), "no improvement among tested single interventions" ≠ "B0 stable."

---

# PART B — Extended Training Budget

## B.1 B0 — Existing Phase 10C reference (not retrained; original schedule; seed42; protocol differs; measured)
- Final checkpoint reward 126.6 @ episode 400 / ~28,163 steps; final training episode reward 44; best evaluation 275.2 @ episode 125; eval checkpoints every 25 episodes × 10 episodes on seeds 10042..10051; total env steps 28,163; original schedule ε episode-exponential 1.0→0.05/200. Full Phase 10C eval timeline in `reports/phase_reports/PHASE_10C_INSTRUMENTED_BASELINE.md`. Phase 4 best-checkpoint re-eval separate (20 eps base_seed 2000 mean 295.05 ± 67.78) — not part of this comparison.
- Track A B0 (same protocol as B1ext; 5 seeds; 100k): final 419.53 ± 179.93; 4/5 perfect; B0-restricted(3 seeds) final 500.0; best 500.

## B.2 B1ext per-seed (n=3; measured)
| Seed | Final mean | Final median | Final std | Final success | Best mean | Best @step | Last3 | Wall s |
|---|---|---|---|---|---|---|---|---|
| 42 | 477.11 | 500.0 | 83.09 | 0.920 | 500.00 | 70000 | 435.69 | 115.0 |
| 123 | 500.00 | 500.0 | 0.00 | 1.000 | 500.00 | 50000 | 498.72 | 118.8 |
| 456 | 123.02 | 122.0 | 7.95 | 0.000 | 500.00 | 40000 | 273.90 | 117.6 |

## B.3 B1ext aggregate (n=3; mean ± std across seeds; measured)
- Final checkpoint mean reward 366.71 ± 211.35; final checkpoint median 374.00 ± 218.24; **final success rate (≥475) 0.640 ± 0.556**; final mean episode length 366.71 ± 211.35; best validation checkpoint mean 500.00 ± 0.000; best checkpoint step 53,333 ± 15,275; `mean_last3` 402.77 ± 115.97; wall ~117 ± 2 s/run.
- **Paired vs B0-restricted** `[42,123,456]`: final `n_better=0/3`, Δmean **−133.29 ± 211.35**; best `n_better=0/3`, Δmean 0; `last3` Δmean +108.2 (but **final** Δmean −133.3); B0-restricted final mean 500.0; B1ext final mean 366.7. B1ext evaluated checkpoints 8–10 for `last3`, whose mean can exceed B0 on `last3` while checkpoint-10 (`final`) does not.
- **Success-rate comparison:** B1ext 0.64 vs B0-restricted 1.00 (final); B1ext 1.00 vs B0 1.00 (best); both arms reach best=500; B1ext doesn't add new capability, only shifts checkpoint placement.
- **Runtime comparison:** B1ext ~117 s/run (3-parallel, idle machine); B0 restricted ~179 s (8-parallel); B0 5-seed ~179 s; Phase 10C ~48.6 s for 28k steps (instrumented; not controlled); **not a controlled runtime metric.**
- **Learning curves:** `experiments/raw/phase11_extended/analysis/learning_curves.png`.
- **Expansion rule:** not promising + repeatable vs B0 on 3 seeds → **not expanded** to seeds 789/2026; budget/schedule/protocol not reduced.

## B.4 Phase 10C reference results (original; measured; verbatim from Phase 10C report; shared Phase 4 results verified equal)
Best evaluation reward 275.2 (ep125); final evaluation reward 126.6 (ep400); final training episode reward 44; total env steps 28,163; num parameters 17,410; checkpoint `best.pt` @ ep125 step 2876 `best_eval_mean_reward=275.2`. No Phase 10C number was recomputed with a different protocol for this comparison.

---

# PART C — Interpretation

### C.1 Did orthogonal initialization improve performance?
**Not supported.** B1 (Phase 11 Track A, 5 seeds, only change = orthogonal init per Phase 10D-B: hidden gain √2, output gain 1.0, zero biases; verified applied to online+target): final paired Δmean −58.5 vs B0; only 1/5 paired better; 3/5 solved vs B0 4/5; across-seed variance not reduced. B1 aggregate `last3` higher but `final` lower. Orthogonal init changes *initial* conditions only; it did not prevent late-checkpoint collapse or improve retention in this run.

### C.2 Did Double DQN improve performance?
**Not supported.** B2 (only change: online argmax → target evaluate; terminated-only bootstrap preserved; unit-tested): paired final Δmean −125.0; 1/5 better; 2/5 solved; higher across-seed variance. No improvement over B0. Theoretical motivation (reduced overestimation) not confirmed here; Phase 10D-A Q-margin analysis didn't require it. (No claim about other hyperparameters.)

### C.3 Did soft target updates improve performance?
**Not supported.** B3 (only change: Polyak τ=0.005 every step; no hard sync; target init unchanged; unit-tested `θ_t←(1−τ)θ_t+τθ_o`, exact relative contraction test): paired final Δmean −127.6; 0/5 better; 2/5 solved. No retention improvement. (Whether other τ would help = inconclusive; not tested; no tuning on eval.)

### C.4 Did extended training improve performance?
**Mixed, not supported as an isolated improvement.** B1ext changes budget + epsilon schedule (+evaluation schedule); **cannot attribute to training duration alone.** B1ext reaches best=500 all seeds; final retention is 0/3 better than B0 on paired seeds; B1ext final mean (366.7) < B0-restricted (500); seed123 mid-training smoother but not final; late-checkpoint collapse persists. B0 Track A at 100k already shows improvement over Phase 10C's 28k original (419.5 vs 126.6 on its protocol) but that comparison also spans protocol; can't attribute B0's improvement to budget alone either. B1ext final success 0.64 vs B0 restricted 1.0. Late checkpoints at B0/B1ext can dip after being solved; best checkpoint saves 500 anyway.

### C.5 Did the step-based epsilon schedule help maintain or improve late-training performance?
**Not supported in this test.** Step-linear ε 1.0→0.1@20k hold 0.1 (higher floor than Phase 10C 0.05; reached 0.1 at step 20k instead of decaying by episode) did not produce better late checkpoints than B0. B1ext `mean_last3` aggregate slightly exceeds B0 on restricted seeds **but final checkpoint does not**; per-seed mixed (seed123 last3 good + final good; seed42 last3 better than B0 + final slightly worse; seed456 last3 +8 + final collapse). Confounded with budget; cannot separate ε schedule from extended duration; no test of ε-floor=0.05 step-based; not tuned. Late-training performance in B0 itself oscillates even with ε floor 0.05, so schedule alone doesn't explain B0 collapse.

### C.6 Which configuration has the strongest repeatable results?
**B0** (original Phase 10C learning config + standard DQN target + default init + hard sync every 500 + ε Phase10C episode schedule; `best.pt` validation checkpoint selection), evaluated at 100k-step Track A: final 419.5±179.9 (4/5 perfectly solved); original Phase 10C at 28k on its own protocol: best 275.2/final 126.6 seed42. **Best checkpoint evidence:** every arm reaches best=500 in every seed at *some* checkpoint; retention to final and across-seed reliability separate them; B0 has the best final-checkpoint reliability. Among evaluated alternatives none is "stronger repeatable." Best checkpoint vs final checkpoint must not be conflated.

### C.7 Which findings remain inconclusive?
- Mechanistic attribution for B0's across-seed collapse / oscillation (Phase 10D-A H1/H4/H5/H7 unresolved; Phase 10E probe evidence not causal).
- Whether any tested intervention helps under *other* seeds, budgets, checkpoint schedules, or hyperparameters (none tuned; restrictions).
- B1ext schedule vs duration vs evaluation-schedule decomposition (confounded); whether ε floor 0.05 vs 0.1 or shorter/longer decay would help (not tested); expansion to 5 seeds not triggered.
- Combinations (e.g. B0 + extended budget + step epsilon; B1/B2/B3 + B1ext) — **not launched**; per restrictions, no combining unevaluated interventions.
- Whether B1 `last3` aggregate hint would persist with `final`-checkpoint selection changed — can't; protocol fixed.

---

# PART D — Recommendation

**Adopt B0** (original Phase 10C learning configuration; default initialization; standard DQN target; hard target sync every 500 env steps; Phase 10C epsilon schedule; Adam lr1e-3; batch64; replay 10k/min1k; `[128,128]` ReLU; γ0.99; clip10), keep **`best.pt` validation checkpoint selection** (all arms reach best=500; B0 retains best reliability at final), i.e. **no new intervention**, while B0's across-seed final instability remains a known issue. Recommendation rests on measured paired multi-seed comparisons, not one seed/episode. No intervention shown to improve reliably; don't combine interventions that have not been independently evaluated. If a next controlled experiment is authorized, candidates in measured order are unresolved inconclusive items in §C.7 (multi-seed confirmation / diagnosis first per Phase 10D-A recommendations), **not** silently adopting B1ext. 

---

# Appendix — Deviations, failed runs, restrictions honored

- **Failed runs:** none in Track A (20/20) or Track B (3/3); no retries; no run modified. Smoke tests (Track A per-arm + Track B) are labeled smoke, tmp dirs, excluded.
- **Deviations disclosed:** Track A epsilon remains Phase 10C episode-based (not step-based); Track B epsilon floor 0.1 not 0.05; evaluation schedule Phase 11 choices; episode reset seeds `seed+episode`; budget counted in env steps not episodes; evaluation seed set 100000..100099 per checkpoint; `phase11*` config metadata keys inert; runtime not controlled; wall-clock reported not claimed; no checkpoint format change (additive `agent.initialization` key; `double_dqn` only in `agent.config`); epsilon trace per-episode history in Track B recorded per-step spy test rather than persisted per-step log (per-step value verified); no `source_commit` (no commits) — `source_sha256` + `config_sha256`.
- **Restrictions honored:** no training launched outside this explicitly authorized Phase 11; only Track A + Track B executed; Phase 10D-B `protocol_orthogonal_vs_default/` prepared configs remain unlaunched; no LR annealing; no LR changes; no budget changes within Track A; no unrelated refactoring; no changes to Track A while it was running; no concurrent heavy training (Track B launched only after Track A process count reached 0; lightweight smoke tests on idle machine excluded; Track A 8-way + Track B 3-way not overlapped); no shared-source conflicts (Track B modified no `src/`; added only `scripts/run_phase11_extended.py`, `tests/test_phase11_extended.py`, `experiments/raw/phase11_extended/**`; failed delegated attempts changed nothing); no Git commit/push; earlier artifacts byte-identical.
- **Agent delegation:** herd unavailable (not in Herdr pane); T3 delegates attempted for A1 + B1 but failed on provider protocol error; verification + analysis performed by coordinator with identical checks; failure did not affect runs; report honestly notes this.
- **Files inspected/modified for Part C:** created this report; reads only. See per-phase reports for exact file lists.
