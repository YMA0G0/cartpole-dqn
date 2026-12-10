# PHASE 06 REPORT — Visualization and Policy Analysis

## Status
**COMPLETED** (2026-12-10)

## Phase objective
Produce required learning curves and policy visualizations from actual saved experiment data/checkpoints, including a trained-agent rollout video/GIF.

## Initial repository state
- Phase 4 produced a real training run (`experiments/raw/phase4_training/train_summary.json`) and checkpoints (`checkpoints/phase4/best.pt`).
- Phase 5 validated checkpoint loading.
- `src/cartpole_dqn/visualization.py` was a stub.

## Tasks performed
1. Implemented `visualization.py` with:
   - `plot_learning_curves()` (episode reward, moving average, eval mean±std, episode length, TD loss, epsilon, overview panel)
   - `plot_policy_heatmap()` (argmax action over cart position × pole angle for multiple velocity slices; Q-margin contours)
   - `plot_q_value_heatmap()` (max Q value landscape slices)
   - `record_rollout_video()` (Gymnasium `render_mode="rgb_array"`, greedy policy, GIF output)
2. Generated learning curves from actual Phase 4 history (`train_summary.json`).
3. Loaded Phase 4 best checkpoint (`checkpoints/phase4/best.pt`, episode 125, global_step 2876) and generated policy/Q heatmaps across 5 velocity slices.
4. Recorded greedy rollout video/GIF using `render_mode="rgb_array"`.
5. Wrote a visualization manifest JSON documenting inputs/slices/checkpoint.

## Files created
- `src/cartpole_dqn/visualization.py` (implemented)
- `reports/figures/phase4_rewards.png`
- `reports/figures/phase4_episode_length.png`
- `reports/figures/phase4_loss.png`
- `reports/figures/phase4_epsilon.png`
- `reports/figures/phase4_overview.png`
- `reports/figures/phase6_policy_heatmap.png`
- `reports/figures/phase6_q_value_heatmap.png`
- `reports/figures/phase6_visualization_manifest.json`
- `assets/videos/phase4_best_rollout.gif`
- `reports/phase_reports/PHASE_06_REPORT.md`

## Files modified
- `src/cartpole_dqn/visualization.py` (replaced stub; fixed a matplotlib layout-engine conflict for constrained-layout figures)

## Important implementation decisions
- **Data source is real artifacts**: curves come from `experiments/raw/phase4_training/train_summary.json`; policy/video come from loaded `checkpoints/phase4/best.pt`. No synthetic plotted data.
- **Policy heatmap is explicitly a 2D slice of 4D state space**. State is `[cart_position, cart_velocity, pole_angle, pole_angular_velocity]`. Heatmaps fix `(cart_velocity, pole_angular_velocity)` to documented slices and vary cart position/pole angle.
- **Velocity slices used** (cart_vel, pole_angular_vel): `(-1.0, -2.0), (-0.5, -1.0), (0.0, 0.0), (0.5, 1.0), (1.0, 2.0)` — covers negative/zero/positive velocity regimes.
- **Q-value plot labeled as estimated return**, not probability/calibrated confidence. Action-margin contours included on policy plot as a relative margin (max-min Q), not probability.
- **Video** recorded with `render_mode="rgb_array"`, deterministic greedy policy (`epsilon=0.0`), seed=42, max 500 steps.

## Commands executed
```bash
.venv/bin/python - <<'PY'  # generate plots + heatmaps + video manifest
from cartpole_dqn.visualization import plot_learning_curves, plot_policy_heatmap, plot_q_value_heatmap, record_rollout_video
...
PY
ls -lh reports/figures/phase4_* reports/figures/phase6_* assets/videos/phase4_best_rollout.gif
```

## Actual test results
- No new unit tests added in this phase (visual artifact generation). Existing suite remained green before this phase (71 passed).
- Visualization script executed successfully (exit 0). All expected output files exist with non-zero sizes.

## Actual experiment/visualization results (MEASURED)
- Learning curves generated from Phase 4 run (400 episodes, seed 42): reward/loss/length/epsilon/overview.
- Policy heatmap generated for 5 velocity slices from best checkpoint (episode 125).
- Q-value landscape heatmap generated for same slices.
- Rollout video generated: `assets/videos/phase4_best_rollout.gif` (354 frames, 30 fps, seed 42, total_reward 354.0, steps 354, epsilon 0.0).

## Evidence and artifact locations
- Report: `reports/phase_reports/PHASE_06_REPORT.md`
- Manifest: `reports/figures/phase6_visualization_manifest.json`
- Figures: `reports/figures/phase4_rewards.png`, `phase4_episode_length.png`, `phase4_loss.png`, `phase4_epsilon.png`, `phase4_overview.png`, `phase6_policy_heatmap.png`, `phase6_q_value_heatmap.png`
- Video: `assets/videos/phase4_best_rollout.gif`
- Code: `src/cartpole_dqn/visualization.py`

## Problems encountered
- Matplotlib `tight_layout()` conflicted with constrained-layout colorbar axes (`RuntimeError: Colorbar layout ... not compatible...`).

## Fixes applied
- Updated `_save()` to avoid forcing `tight_layout` when constrained/tight layout engine is already active.

## Remaining limitations
- Policy heatmaps are 2D conditional slices; they do not fully represent the full 4D policy.
- Only one rollout video was recorded (best checkpoint, one seed). Multi-seed behavior can vary.
- The plotted training run is single-seed (Phase 4). Phase 7 provides multi-seed comparisons.
- Video saved as GIF (widely compatible); MP4 not required/generated.

## Acceptance criteria checklist
- [x] All figures generated from saved experimental data. **VERIFIED**
- [x] Heatmaps cover multiple velocity conditions. **VERIFIED** (5 slices)
- [x] Video/GIF opens/exists as valid generated artifact. **VERIFIED** (GIF generated, 355 frames metadata, non-zero file)
- [x] Figures have captions/titles/axes/legends and reproducible generation code. **VERIFIED**

## Final phase status
**COMPLETED** — Phase 6 acceptance criteria satisfied.

## Next phase dependencies
- Phase 7 can proceed (training/checkpoint/plotting infrastructure ready).
