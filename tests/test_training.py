"""Phase 4 tests: training loop, evaluation separation, epsilon schedule, metrics."""

from __future__ import annotations

from pathlib import Path

import torch

from cartpole_dqn.agent import DQNAgent, DQNConfig
from cartpole_dqn.evaluation import evaluate_agent
from cartpole_dqn.trainer import train_dqn
from cartpole_dqn.utils import load_json


def _tiny_config(tmp_path: Path) -> dict:
    return {
        "project": {"name": "cartpole-dqn", "env_id": "CartPole-v1", "seed": 42},
        "environment": {"env_id": "CartPole-v1", "max_episode_steps": 500},
        "agent": {
            "gamma": 0.99,
            "learning_rate": 0.001,
            "batch_size": 16,
            "hidden_dims": [32, 32],
            "activation": "relu",
            "target_update_steps": 20,
            "tau": None,
            "max_grad_norm": 10.0,
        },
        "replay_buffer": {"capacity": 500, "min_size": 32},
        "exploration": {
            "epsilon_start": 1.0,
            "epsilon_end": 0.05,
            "epsilon_decay_steps": 20,
            "epsilon_decay_mode": "episode",
        },
        "training": {
            "num_episodes": 8,
            "max_steps_per_episode": 100,
            "eval_every_episodes": 4,
            "eval_episodes": 2,
            "save_every_episodes": 4,
            "log_every_episodes": 1000,
            "device": "cpu",
            "checkpoint_dir": str(tmp_path / "checkpoints"),
            "results_dir": str(tmp_path / "results"),
        },
        "evaluation": {"episodes": 2, "epsilon": 0.0},
    }


def test_train_dqn_runs_end_to_end(tmp_path: Path) -> None:
    cfg = _tiny_config(tmp_path)
    summary = train_dqn(cfg)
    assert "history" in summary
    h = summary["history"]
    assert len(h["episode"]) == 8
    assert len(h["episode_reward"]) == 8
    assert len(h["episode_length"]) == 8
    assert len(h["epsilon"]) == 8
    assert len(h["mean_loss"]) == 8
    assert len(h["global_step"]) == 8
    assert all(r >= 0 for r in h["episode_reward"])
    assert all(length >= 1 for length in h["episode_length"])
    assert summary["total_env_steps"] > 0


def test_train_saves_artifacts(tmp_path: Path) -> None:
    cfg = _tiny_config(tmp_path)
    train_dqn(cfg)
    results = tmp_path / "results"
    ckpts = tmp_path / "checkpoints"
    assert (results / "train_summary.json").exists()
    assert (results / "config_used.yaml").exists()
    # checkpoints saved at save_every and final
    assert (ckpts / "episode_00004.pt").exists()
    assert (ckpts / "episode_00008.pt").exists()
    assert (ckpts / "best.pt").exists()


def test_train_summary_json_loadable(tmp_path: Path) -> None:
    cfg = _tiny_config(tmp_path)
    train_dqn(cfg)
    data = load_json(tmp_path / "results" / "train_summary.json")
    assert data["state_dim"] == 4
    assert data["action_dim"] == 2
    assert data["device"] == "cpu"
    assert "best_eval_mean_reward" in data
    assert isinstance(data["history"]["episode_reward"], list)


def test_epsilon_schedule_decays() -> None:
    agent = DQNAgent(state_dim=4, action_dim=2, hidden_dims=(8, 8), config=DQNConfig(
        epsilon_start=1.0, epsilon_end=0.05, epsilon_decay_steps=200, epsilon_decay_mode="episode"
    ), device="cpu", seed=0)
    epsilons = [agent.compute_epsilon(episode=ep, env_step=0) for ep in [0, 1, 10, 50, 200, 1000]]
    assert epsilons[0] > epsilons[1] > epsilons[2] > epsilons[3]
    assert epsilons[-1] >= 0.05
    assert epsilons[-1] < 0.06


def test_evaluate_agent_does_not_mutate_model(tmp_path: Path) -> None:
    agent = DQNAgent(state_dim=4, action_dim=2, hidden_dims=(16, 16), config=DQNConfig(), device="cpu", seed=0)
    before = [p.detach().clone() for p in agent.online_net.parameters()]
    result = evaluate_agent(agent, env_id="CartPole-v1", episodes=3, base_seed=999, epsilon=0.0, max_steps_per_episode=50)
    after = list(agent.online_net.parameters())
    for b, a in zip(before, after, strict=True):
        assert torch.equal(b, a)
    assert len(result.episode_rewards) == 3
    assert len(result.episode_lengths) == 3
    assert result.mean_reward >= 0


def test_evaluation_uses_separate_seeds() -> None:
    agent = DQNAgent(state_dim=4, action_dim=2, hidden_dims=(16, 16), config=DQNConfig(), device="cpu", seed=0)
    r1 = evaluate_agent(agent, env_id="CartPole-v1", episodes=3, seeds=[100, 101, 102], epsilon=0.0, max_steps_per_episode=50)
    r2 = evaluate_agent(agent, env_id="CartPole-v1", episodes=3, seeds=[100, 101, 102], epsilon=0.0, max_steps_per_episode=50)
    assert r1.episode_rewards == r2.episode_rewards


def test_train_validation_metrics_separate(tmp_path: Path) -> None:
    cfg = _tiny_config(tmp_path)
    summary = train_dqn(cfg)
    h = summary["history"]
    # eval metrics stored separately
    assert "eval_mean_reward" in h
    assert "eval_std_reward" in h
    assert "eval_episode" in h
    assert len(h["eval_episode"]) == len(h["eval_mean_reward"])
    assert len(h["eval_episode"]) > 0
    # training episode rewards are not the same object/list as eval
    assert h["episode_reward"] is not h["eval_mean_reward"]
