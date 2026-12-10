# Notebooks

## CartPole_DQN_Project_Showcase.ipynb

Publication-quality interactive presentation of the whole project
(overview → MDP/DQN mathematics → implementation → methodology → training
dynamics → Phase 11 results → lessons/limitations/conclusion).
Outputs are stored in the notebook, so it renders on GitHub without execution.

To re-execute it yourself:

```bash
# from the repository root, inside the project environment
pip install -e '.[dev]'
python -m ipykernel install --user --name cartpole-dqn --display-name "CartPole DQN (project venv)"
jupyter lab notebooks/CartPole_DQN_Project_Showcase.ipynb
# or headless:
python -m jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.kernel_name=cartpole-dqn notebooks/CartPole_DQN_Project_Showcase.ipynb
```

Notes:

- No training is launched. Code cells load recorded artifacts
  (`experiments/raw/phase10/baseline_seed42/`, Phase 11 analysis summaries)
  or the published inference checkpoint when present, and fall back to the
  exact measured values transcribed from the phase reports otherwise
  (fallback is labelled in-cell). Charts therefore use genuine recorded data.
- Relative image paths (`../docs/assets/...`) resolve from this directory.
