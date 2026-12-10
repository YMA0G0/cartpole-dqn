"""Phase 5 tests: checkpoint save/load/resume."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from cartpole_dqn.agent import DQNAgent, DQNConfig
from cartpole_dqn.checkpoint import load_checkpoint, save_checkpoint
from cartpole_dqn.replay_buffer import ReplayBuffer


def _make_agent(seed: int = 0) -> DQNAgent:
    cfg = DQNConfig(gamma=0.99, learning_rate=0.001, batch_size=8, target_update_steps=10, max_grad_norm=10.0)
    return DQNAgent(state_dim=4, action_dim=2, hidden_dims=(16, 16), config=cfg, device="cpu", seed=seed)


def _fill_buffer(buf: ReplayBuffer, n: int = 20) -> None:
    rng = np.random.default_rng(0)
    for i in range(n):
        s = rng.normal(size=4).astype(np.float32)
        ns = rng.normal(size=4).astype(np.float32)
        buf.push(s, int(i % 2), float(i) * 0.1, ns, terminated=(i % 7 == 0), truncated=(i % 5 == 0 and i % 7 != 0))


def test_save_load_round_trip_model_outputs(tmp_path: Path) -> None:
    agent = _make_agent(0)
    buf = ReplayBuffer(capacity=50, seed=0)
    _fill_buffer(buf, 20)
    # mutate agent by training once
    for _ in range(5):
        agent.update(buf)

    x = torch.randn(4, 4)
    agent.online_net.eval()
    agent.target_net.eval()
    with torch.no_grad():
        out_online_before = agent.online_net(x).clone()
        out_target_before = agent.target_net(x).clone()

    ckpt = tmp_path / "ckpt.pt"
    save_checkpoint(
        ckpt,
        agent=agent,
        replay_buffer=buf,
        episode=7,
        global_step=123,
        epsilon=0.42,
        config={"env_id": "CartPole-v1", "seed": 0},
        training_history={"episode_reward": [1.0, 2.0]},
        extra={"note": "test"},
    )

    agent2 = _make_agent(999)
    buf2 = ReplayBuffer(capacity=50, seed=999)
    payload = load_checkpoint(ckpt, agent=agent2, replay_buffer=buf2, map_location="cpu", restore_rng=False)

    agent2.online_net.eval()
    agent2.target_net.eval()
    with torch.no_grad():
        out_online_after = agent2.online_net(x)
        out_target_after = agent2.target_net(x)

    assert torch.allclose(out_online_before, out_online_after)
    assert torch.allclose(out_target_before, out_target_after)
    assert payload["episode"] == 7
    assert payload["global_step"] == 123
    assert abs(payload["epsilon"] - 0.42) < 1e-9
    assert payload["config"]["env_id"] == "CartPole-v1"
    assert payload["training_history"]["episode_reward"] == [1.0, 2.0]


def test_save_load_optimizer_state(tmp_path: Path) -> None:
    agent = _make_agent(0)
    buf = ReplayBuffer(capacity=50, seed=0)
    _fill_buffer(buf, 30)
    for _ in range(3):
        agent.update(buf)
    # optimizer should have state
    assert len(agent.optimizer.state) > 0

    ckpt = tmp_path / "ckpt.pt"
    save_checkpoint(ckpt, agent=agent, replay_buffer=buf, episode=1, global_step=30, epsilon=0.9, config={})

    agent2 = _make_agent(1)
    buf2 = ReplayBuffer(capacity=50, seed=1)
    load_checkpoint(ckpt, agent=agent2, replay_buffer=buf2, map_location="cpu", restore_rng=False)

    # Compare optimizer state dict tensors
    sd1 = agent.optimizer.state_dict()
    sd2 = agent2.optimizer.state_dict()
    assert sd1.keys() == sd2.keys()
    # param group hyperparams
    assert sd1["param_groups"][0]["lr"] == sd2["param_groups"][0]["lr"]
    # state tensors
    for k in sd1["state"].keys():
        for kk in sd1["state"][k].keys():
            v1 = sd1["state"][k][kk]
            v2 = sd2["state"][k][kk]
            if torch.is_tensor(v1):
                assert torch.allclose(v1, v2)
            else:
                assert v1 == v2


def test_replay_buffer_round_trip(tmp_path: Path) -> None:
    buf = ReplayBuffer(capacity=10, seed=123)
    _fill_buffer(buf, 7)
    ckpt = tmp_path / "ckpt.pt"
    agent = _make_agent(0)
    save_checkpoint(ckpt, agent=agent, replay_buffer=buf, episode=0, global_step=0, epsilon=1.0, config={})

    buf2 = ReplayBuffer(capacity=10, seed=999)
    agent2 = _make_agent(0)
    load_checkpoint(ckpt, agent=agent2, replay_buffer=buf2, map_location="cpu", restore_rng=False)

    assert len(buf2) == len(buf)
    assert buf2._pos == buf._pos
    # same content in same order
    assert np.allclose(buf2._actions[: len(buf2)], buf._actions[: len(buf)])
    assert np.allclose(buf2._rewards[: len(buf2)], buf._rewards[: len(buf)])
    assert np.array_equal(buf2._terminated[: len(buf2)], buf._terminated[: len(buf)])
    assert np.array_equal(buf2._truncated[: len(buf2)], buf._truncated[: len(buf)])
    for i in range(len(buf)):
        assert np.allclose(buf2._states[i], buf._states[i])  # type: ignore[index]
        assert np.allclose(buf2._next_states[i], buf._next_states[i])  # type: ignore[index]


def test_resume_training_continues(tmp_path: Path) -> None:
    # small real training run, save, resume
    from cartpole_dqn.trainer import train_dqn

    cfg = {
        "project": {"name": "cartpole-dqn", "env_id": "CartPole-v1", "seed": 7},
        "environment": {"env_id": "CartPole-v1", "max_episode_steps": 500},
        "agent": {"gamma": 0.99, "learning_rate": 0.001, "batch_size": 16, "hidden_dims": [16, 16], "activation": "relu", "target_update_steps": 20, "tau": None, "max_grad_norm": 10.0},
        "replay_buffer": {"capacity": 200, "min_size": 16},
        "exploration": {"epsilon_start": 1.0, "epsilon_end": 0.05, "epsilon_decay_steps": 20, "epsilon_decay_mode": "episode"},
        "training": {"num_episodes": 4, "max_steps_per_episode": 50, "eval_every_episodes": 2, "eval_episodes": 2, "save_every_episodes": 2, "log_every_episodes": 1000, "device": "cpu", "checkpoint_dir": str(tmp_path / "ckpts"), "results_dir": str(tmp_path / "res")},
        "evaluation": {"episodes": 2, "epsilon": 0.0},
    }
    train_dqn(cfg)
    ckpt = tmp_path / "ckpts" / "episode_00004.pt"
    assert ckpt.exists()

    # load and do one more update to prove it's usable
    agent = _make_agent(0)
    buf = ReplayBuffer(capacity=200, seed=0)
    payload = load_checkpoint(ckpt, agent=agent, replay_buffer=buf, map_location="cpu", restore_rng=False)
    assert payload["episode"] == 4
    assert len(buf) > 0
    metrics = agent.update(buf)
    assert np.isfinite(metrics["loss"])


def test_checkpoint_metadata_sidecar_written(tmp_path: Path) -> None:
    agent = _make_agent(0)
    ckpt = tmp_path / "model.pt"
    save_checkpoint(ckpt, agent=agent, replay_buffer=None, episode=1, global_step=2, epsilon=0.5, config={"a": 1})
    meta = ckpt.with_suffix(".pt.meta.json")
    assert meta.exists()
    import json
    data = json.loads(meta.read_text())
    assert data["episode"] == 1
    assert data["global_step"] == 2
    assert data["has_replay_buffer"] is False


def test_load_missing_checkpoint_raises(tmp_path: Path) -> None:
    agent = _make_agent(0)
    try:
        load_checkpoint(tmp_path / "nope.pt", agent=agent)
        raise AssertionError("should have raised")
    except FileNotFoundError:
        pass


def test_load_invalid_payload_raises(tmp_path: Path) -> None:
    bad = tmp_path / "bad.pt"
    torch.save({"not_agent": 1}, bad)
    agent = _make_agent(0)
    try:
        load_checkpoint(bad, agent=agent)
        raise AssertionError("should have raised")
    except ValueError:
        pass
