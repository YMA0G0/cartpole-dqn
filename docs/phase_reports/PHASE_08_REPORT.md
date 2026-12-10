# PHASE 08 REPORT — Cognitive Science Analysis

## Status
**COMPLETED** (2026-12-10)

## Phase objective
Connect the implemented DQN mechanisms to Cognitive Science concepts, grounded in the actual code/algorithm used in this project, while distinguishing computational analogies from biological equivalence.

## Initial repository state
- Phases 0–7 completed (implementation, measured training, evaluation, visualization, experiments).
- Actual implemented mechanisms available for reference: replay buffer (`src/cartpole_dqn/replay_buffer.py`), Q-network/action selection (`network.py`, `agent.py`), TD update/target network (`agent.py`), training loop/evaluation (`trainer.py`, `evaluation.py`).

## Tasks performed
1. Reviewed implemented algorithmic components and Phase 3/4 evidence.
2. Wrote five required cognitive-science connections with equations, code grounding, similarities, limitations, and references.
3. Added explicit caveats against over-claiming biological equivalence.

## Files created
- `reports/phase_reports/PHASE_08_REPORT.md`

## Files modified
- None.

## Cognitive Science connections (grounded)

### 1) Reward Prediction Error and Dopamine / TD Error
**Computational concept (implemented).** In `agent.py`, `compute_td_targets()` computes
\[
y_i = r_i + \gamma \max_{a'} Q_{\theta^-}(s'_i,a') (1-\mathbb{1}_{terminated,i}), \qquad \delta_i = y_i - Q_\theta(s_i,a_i).
\]
The update minimizes squared TD error (MSE) over replayed transitions. The code also reports `td_error_abs_mean`.

**Cognitive science analogy.** Phasic dopamine neuron activity has been modeled as a reward prediction error (RPE): firing increases when outcomes are better than expected and decreases when worse than expected. TD error is a computational RPE signal used in reinforcement learning.

**Similarity.** Both signals encode *unexpected* reward/value information relative to a prediction, and both can drive learning.

**Limitations / non-equivalence.** This is an analogy, not evidence that this DQN is a biological dopamine model. The implementation uses scalar TD errors for gradient descent in an MLP; biological dopamine signaling involves heterogeneous cell populations, neuromodulatory dynamics, brain-region circuitry, timing constraints, and neurotransmitter physiology not represented here.

**References (verifiable).** Schultz, Dayan & Montague (1997), *Science* (dopamine reward prediction error); Sutton & Barto (2018), *Reinforcement Learning: An Introduction* (TD learning).

### 2) Experience Replay and Hippocampal Replay / Memory Consolidation
**Computational concept (implemented).** `ReplayBuffer` stores transitions `(s,a,r,s',terminated,truncated)` in a fixed-capacity circular buffer and samples uniform random mini-batches (`sample()` with `replace=False`). Training (`trainer.py`) pushes each step into replay and learns from sampled batches after warm-up.

**Cognitive science analogy.** Hippocampal replay/reactivation during rest and sleep is associated with memory consolidation and learning. Replay-like reactivation can support transfer/integration of experiences.

**Similarity.** Both reuse past experience after the original event; both can improve learning stability/efficiency by revisiting prior trajectories.

**Limitations / non-equivalence.** DQN replay is uniform random sampling from a FIFO buffer (or simple memory) with no semantic structure, no sleep stages, no hippocampal-neocortical circuitry, and no biologically plausible replay scheduling. Biological replay is structured, temporally organized, and context-dependent; our buffer is an engineering mechanism.

**References.** Mnih et al. (2015), *Nature* (experience replay in DQN); Foster & Wilson (2006), *Nature* (hippocampal replay); O'Neill et al. (2010), *Trends in Neurosciences* (replay/consolidation review).

### 3) Exploration vs. Exploitation (Epsilon-Greedy)
**Computational concept (implemented).** `DQNAgent.select_action()` chooses a random action with probability $\epsilon$ and `argmax_a Q(s,a)` otherwise. `compute_epsilon()` decays epsilon by
\[
\epsilon_t = \epsilon_{min} + (\epsilon_0-\epsilon_{min})e^{-t/200}.
\]
Evaluation uses greedy/no exploration (`epsilon=0.0`).

**Cognitive science analogy.** Humans/animals balance exploring uncertain options with exploiting known rewarding options. Epsilon-greedy is a simple formalization of this tradeoff.

**Similarity.** Both capture the tension between information gathering and reward maximization.

**Limitations / non-equivalence.** Epsilon-greedy is random and state-agnostic (except through epsilon schedule). Biological exploration can be directed by uncertainty, novelty, curiosity, context, and internal models. It is not equivalent to a full biological exploration mechanism.

**References.** Sutton & Barto (2018) (exploration-exploitation); Daw et al. (2006), *Nature* (uncertainty-guided exploration in humans).

### 4) Value Estimation and Orbitofrontal/Value-Based Decision Making
**Computational concept (implemented).** The Q-network maps state to action values $Q_\theta(s,a)$, estimates of expected discounted return for taking action $a$ in state $s$. Policy selection uses argmax Q (greedy) or epsilon-greedy.

**Cognitive science analogy.** Orbitofrontal cortex (OFC) and related valuation networks are implicated in representing expected value / outcome value to guide choice. DQN action values are a computational analogue of value estimates used for decision-making.

**Similarity.** Both involve representing predicted outcomes/values and using them to select actions.

**Limitations / non-equivalence.** DQN Q-values are learned scalar estimates from pixels/state features for a narrow task; they are not calibrated probabilities and can be overestimated/noisy (observed instability in our runs). OFC value representations are distributed, context-sensitive, multi-attribute, and embedded in broader emotional/social/physiological systems.

**References.** Sutton & Barto (2018) (value functions); Padoa-Schioppa & Assad (2006), *Nature* (OFC encoding of subjective value); Wallis (2007), *Annu. Rev. Neurosci.* (OFC decision value review).

### 5) Model-Free vs. Model-Based Learning
**Computational concept (implemented).** This project implements standard DQN: it learns action values directly from experienced transitions and replayed TD updates. It does **not** learn an environment transition model $P(s'|s,a)$ and does not plan by simulating rollouts with a learned model.

**Cognitive science analogy.** Dual-process theories distinguish model-free learning (habitual/cache values) from model-based planning (using an internal model). DQN is model-free in this taxonomy.

**Similarity.** Model-free DQN and model-free/habitual accounts both rely on learned cached values updated by prediction errors rather than explicit planning.

**Limitations / non-equivalence.** Human decision-making often combines model-free and model-based systems; DQN here has no planning module, no uncertainty-aware arbitration, and no prefrontal model-based controller. Mapping to basal ganglia (habit/model-free) and prefrontal cortex (planning/model-based) is a useful organizing analogy but not a one-to-one biological identification.

**References.** Sutton & Barto (2018); Daw, Niv & Dayan (2005), *Nature Neuroscience* (model-based/model-free arbitration); Dolan & Dayan (2013), *Neuron* (goals/habits review).

## Claims grounded in this project
- We implemented TD target/error and observed TD loss behavior during training (`td_error_abs_mean`, loss curves). **VERIFIED/MEASURED**.
- We implemented replay buffer sampling and used it in training. **VERIFIED/TESTED**.
- We implemented epsilon-greedy with exponential decay and separate greedy evaluation. **VERIFIED/TESTED**.
- We implemented value-based action selection from Q-network outputs. **VERIFIED/TESTED**.
- We did not implement a learned dynamics model or planning; implementation is model-free DQN. **VERIFIED**.

## Problems encountered
- None. Main risk was over-claiming biological equivalence; addressed with explicit limitations.

## Remaining limitations
- No neuroscience experiments were run; this is a conceptual/algorithmic mapping report grounded in implementation.
- References are standard, widely cited works; full bibliographic formatting will be finalized in Phase 9 report.

## Acceptance criteria checklist
- [x] All five concepts discussed. **VERIFIED**
- [x] Every computational claim is technically correct relative to implementation. **VERIFIED**
- [x] Biological analogies distinguished from established equivalences. **VERIFIED**
- [x] References included. **VERIFIED**
- [x] No unsupported neuroscience claims. **VERIFIED**

## Final phase status
**COMPLETED**

## Next phase dependencies
- Phase 9 can proceed (integration, QA, final report).
