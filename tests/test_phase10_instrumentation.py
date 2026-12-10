"""Phase 10B tests: instrumentation diagnostics, non-interference, compatibility."""

from __future__ import annotations

import copy
import random
from pathlib import Path

import numpy as np
import torch

from cartpole_dqn.agent import DQNAgent, DQNConfig, compute_parameter_l2_distance
from cartpole_dqn.checkpoint import load_checkpoint, save_checkpoint
from cartpole_dqn.evaluation import evaluate_agent
from cartpole_dqn.replay_buffer import ReplayBuffer
from cartpole_dqn.trainer import train_dqn
from cartpole_dqn.utils import load_json


def _make_agent(*, seed: int = 0, **kwargs) -> DQNAgent:
    defaults = dict(
        gamma=0.99,
        learning_rate=1e-3,
        batch_size=8,
        target_update_steps=10,
        tau=None,
        max_grad_norm=10.0,
        epsilon_start=1.0,
        epsilon_end=0.05,
        epsilon_decay_steps=200,
        epsilon_decay_mode="episode",
    )
    defaults.update(kwargs)
    cfg = DQNConfig(**defaults)
    return DQNAgent(state_dim=4, action_dim=2, hidden_dims=(16, 16), config=cfg, device="cpu", seed=seed)


def _fill_buffer(seed: int = 0, n: int = 40) -> ReplayBuffer:
    buf = ReplayBuffer(capacity=100, seed=seed)
    rng = np.random.default_rng(seed)
    for _ in range(n):
        s = rng.normal(size=4).astype(np.float32)
        ns = rng.normal(size=4).astype(np.float32)
        a = int(rng.integers(0, 2))
        r = float(rng.normal())
        term = bool(rng.random() < 0.1)
        trunc = bool((not term) and rng.random() < 0.1)
        buf.push(s, a, r, ns, term, trunc)
    return buf


def _snapshot_agent(agent: DQNAgent) -> dict[str, object]:
    return {
        "online": {k: v.detach().cpu().clone() for k, v in agent.online_net.state_dict().items()},
        "target": {k: v.detach().cpu().clone() for k, v in agent.target_net.state_dict().items()},
        "optim": copy.deepcopy(agent.optimizer.state_dict()),
        "total_updates": agent.total_updates,
        "total_env_steps": agent.total_env_steps,
    }


def _assert_agent_snapshot_equal(a: dict[str, object], b: dict[str, object]) -> None:
    assert a["total_updates"] == b["total_updates"]
    assert a["total_env_steps"] == b["total_env_steps"]
    for net in ["online", "target"]:
        sa = a[net]  # type: ignore[index]
        sb = b[net]  # type: ignore[index]
        assert sa.keys() == sb.keys()
        for k in sa:
            assert torch.equal(sa[k], sb[k])
    oa = a["optim"]  # type: ignore[assignment]
    ob = b["optim"]  # type: ignore[assignment]
    assert oa.keys() == ob.keys()
    assert oa["param_groups"] == ob["param_groups"]
    assert oa["state"].keys() == ob["state"].keys()
    for k in oa["state"]:
        for kk in oa["state"][k]:
            va, vb = oa["state"][k][kk], ob["state"][k][kk]
            if torch.is_tensor(va):
                assert torch.equal(va, vb)
            else:
                assert va == vb


def _snapshot_buffer(buf: ReplayBuffer) -> dict[str, object]:
    return {
        "size": buf._size,
        "pos": buf._pos,
        "actions": buf._actions.copy(),
        "rewards": buf._rewards.copy(),
        "terminated": buf._terminated.copy(),
        "truncated": buf._truncated.copy(),
        "rng": copy.deepcopy(buf._rng.bit_generator.state),
        "states": None if buf._states is None else [s.copy() for s in buf._states[: buf._size]],
        "next_states": None if buf._next_states is None else [s.copy() for s in buf._next_states[: buf._size]],
    }


def _assert_buffer_snapshot_equal(a: dict[str, object], b: dict[str, object]) -> None:
    assert a["size"] == b["size"]
    assert a["pos"] == b["pos"]
    assert np.array_equal(a["actions"], b["actions"])  # type: ignore[arg-type]
    assert np.array_equal(a["rewards"], b["rewards"])  # type: ignore[arg-type]
    assert np.array_equal(a["terminated"], b["terminated"])  # type: ignore[arg-type]
    assert np.array_equal(a["truncated"], b["truncated"])  # type: ignore[arg-type]
    assert a["rng"] == b["rng"]
    assert len(a["states"]) == len(b["states"])  # type: ignore[arg-type]
    for sa, sb in zip(a["states"], b["states"], strict=True):  # type: ignore[arg-type]
        assert np.array_equal(sa, sb)
    for sa, sb in zip(a["next_states"], b["next_states"], strict=True):  # type: ignore[arg-type]
        assert np.array_equal(sa, sb)


def _snapshot_rng() -> dict[str, object]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.random.get_rng_state().clone(),
    }


def _assert_rng_equal(a: dict[str, object], b: dict[str, object]) -> None:
    assert a["python"] == b["python"]
    np.testing.assert_equal(a["numpy"], b["numpy"])
    assert torch.equal(a["torch"], b["torch"])  # type: ignore[arg-type]


def test_update_returns_existing_and_new_diagnostic_keys() -> None:
    agent = _make_agent(batch_size=16)
    buf = _fill_buffer(seed=0, n=50)
    metrics = agent.update(buf, return_diagnostics=True)
    expected = {
        "loss", "q_mean", "q_max", "target_mean", "td_error_abs_mean", "grad_norm",
        "q_std", "q_min", "target_std", "target_min", "target_max",
        "td_error_mean", "td_error_std", "td_error_min", "td_error_max", "td_error_mse",
        "grad_norm_before_clip", "grad_norm_after_clip", "grad_clipped", "grad_nonfinite",
        "batch_size", "update_index", "next_q_max_mean", "next_q_max_std", "next_q_max_min", "next_q_max_max",
    }
    assert expected.issubset(metrics.keys())
    assert metrics["batch_size"] == 16
    assert metrics["update_index"] == 1
    assert isinstance(metrics["grad_clipped"], bool)
    assert isinstance(metrics["grad_nonfinite"], bool)
    assert np.isfinite(float(metrics["td_error_mse"]))


def test_update_diagnostics_do_not_change_math_vs_plain_update() -> None:
    # Same initial state + same batch sequence (same buffer RNG state) => same resulting model/optimizer.
    torch.manual_seed(123)
    agent_plain = _make_agent(seed=123)
    torch.manual_seed(123)
    agent_diag = _make_agent(seed=123)
    buf_plain = _fill_buffer(seed=99, n=60)
    buf_diag = _fill_buffer(seed=99, n=60)

    m_plain = agent_plain.update(buf_plain, return_diagnostics=False)
    m_diag = agent_diag.update(buf_diag, return_diagnostics=True)

    # Mathematical update outputs should match.
    for key in ["loss", "q_mean", "q_max", "target_mean", "td_error_abs_mean", "grad_norm", "td_error_mse"]:
        assert np.isclose(float(m_plain[key]), float(m_diag[key]), rtol=0, atol=1e-7), key

    # Resulting states should match exactly (diagnostics are read-only / no extra math).
    _assert_agent_snapshot_equal(_snapshot_agent(agent_plain), _snapshot_agent(agent_diag))
    _assert_buffer_snapshot_equal(_snapshot_buffer(buf_plain), _snapshot_buffer(buf_diag))


def test_update_does_not_mutate_replay_buffer_contents_or_rng_beyond_sampling() -> None:
    # update() samples once (expected). Diagnostics must not add extra RNG draws.
    torch.manual_seed(0)
    agent_plain = _make_agent(seed=0)
    torch.manual_seed(0)
    agent_diag = _make_agent(seed=0)
    buf_plain = _fill_buffer(seed=7, n=60)
    buf_diag = _fill_buffer(seed=7, n=60)

    agent_plain.update(buf_plain, return_diagnostics=False)
    rng_after_plain = copy.deepcopy(buf_plain._rng.bit_generator.state)

    agent_diag.update(buf_diag, return_diagnostics=True)
    rng_after_diag = copy.deepcopy(buf_diag._rng.bit_generator.state)

    # Same RNG consumption as plain update (diagnostics add no extra draws).
    assert rng_after_plain == rng_after_diag
    # Buffer contents unchanged by either update (sampling copies out; no mutation).
    fresh = _fill_buffer(seed=7, n=60)
    _ = fresh._rng.choice(fresh._size, size=8, replace=False)  # mirror one sample() draw
    fresh_after_one_sample = _snapshot_buffer(fresh)
    _assert_buffer_snapshot_equal(fresh_after_one_sample, _snapshot_buffer(buf_diag))
    # And plain/diag end states match.
    _assert_buffer_snapshot_equal(_snapshot_buffer(buf_plain), _snapshot_buffer(buf_diag))


def test_diagnostics_computation_does_not_mutate_global_rng() -> None:
    torch.manual_seed(0)
    agent = _make_agent(seed=0)
    buf = _fill_buffer(seed=7, n=60)
    random.seed(123)
    np.random.seed(123)
    torch.manual_seed(123)
    before = _snapshot_rng()
    _ = agent.update(buf, return_diagnostics=True)
    _ = buf.diagnostics_snapshot()
    _ = agent.online_target_param_l2_distance()
    after = _snapshot_rng()
    _assert_rng_equal(before, after)


def test_gradient_clipping_diagnostics_detect_clip() -> None:
    agent = _make_agent(batch_size=8, max_grad_norm=0.001)
    buf = ReplayBuffer(capacity=100, seed=2)
    rng = np.random.default_rng(2)
    for _ in range(30):
        s = rng.normal(size=4).astype(np.float32)
        ns = rng.normal(size=4).astype(np.float32)
        buf.push(s, int(rng.integers(0, 2)), float(rng.normal(scale=10)), ns, False, False)
    metrics = agent.update(buf, return_diagnostics=True)
    assert float(metrics["grad_norm_before_clip"]) > 0.001
    assert bool(metrics["grad_clipped"]) is True
    # post-clip total norm should be <= max_norm (allow tiny fp epsilon)
    assert float(metrics["grad_norm_after_clip"]) <= 0.001 + 1e-5
    assert bool(metrics["grad_nonfinite"]) is False


def test_target_distance_and_sync_diagnostics() -> None:
    agent = _make_agent(target_update_steps=5, tau=None)
    # Initially identical.
    assert compute_parameter_l2_distance(agent.online_net, agent.target_net) == 0.0
    with torch.no_grad():
        for p in agent.online_net.parameters():
            p.add_(0.5)
    d = agent.online_target_param_l2_distance()
    assert d > 0.0

    # No-update case.
    no = agent.maybe_update_target(env_step=3, return_diagnostics=True)
    assert isinstance(no, dict)
    assert no["updated"] is False
    assert no["online_target_param_l2_before"] is None

    # Hard sync case.
    info = agent.maybe_update_target(env_step=5, return_diagnostics=True)
    assert isinstance(info, dict)
    assert info["updated"] is True
    assert info["mode"] == "hard"
    assert info["env_step"] == 5
    assert float(info["online_target_param_l2_before"]) > 0.0
    assert float(info["online_target_param_l2_after"]) == 0.0
    assert agent.online_target_param_l2_distance() == 0.0


def test_soft_update_diagnostics() -> None:
    agent = _make_agent(target_update_steps=999999, tau=0.1)
    with torch.no_grad():
        for p in agent.online_net.parameters():
            p.fill_(1.0)
        for p in agent.target_net.parameters():
            p.fill_(0.0)
    expected_before = float(sum(float(p.numel()) for p in agent.online_net.parameters()) ** 0.5)  # sqrt(sum (1-0)^2)
    info = agent.maybe_update_target(env_step=1, return_diagnostics=True)
    assert isinstance(info, dict)
    assert info["updated"] is True
    assert info["mode"] == "soft"
    assert np.isclose(float(info["online_target_param_l2_before"]), expected_before, atol=1e-5)
    # After tau=0.1 blend toward online(1.0): target becomes 0.1, distance becomes 0.9 * expected_before
    assert np.isclose(float(info["online_target_param_l2_after"]), 0.9 * expected_before, atol=1e-5)
    for p_tgt in agent.target_net.parameters():
        assert torch.allclose(p_tgt, torch.full_like(p_tgt, 0.1))


def test_maybe_update_target_default_bool_compatibility() -> None:
    agent = _make_agent(target_update_steps=5, tau=None)
    assert agent.maybe_update_target(env_step=3) is False
    with torch.no_grad():
        for p in agent.online_net.parameters():
            p.add_(0.1)
    assert agent.maybe_update_target(env_step=5) is True


def test_eval_records_match_result_and_preserve_determinism() -> None:
    agent = _make_agent()
    r1 = evaluate_agent(agent, env_id="CartPole-v1", episodes=3, seeds=[100, 101, 102], epsilon=0.0, max_steps_per_episode=50)
    r2 = evaluate_agent(agent, env_id="CartPole-v1", episodes=3, seeds=[100, 101, 102], epsilon=0.0, max_steps_per_episode=50)
    assert r1.episode_rewards == r2.episode_rewards
    assert r1.episode_lengths == r2.episode_lengths
    assert r1.episode_seeds == [100, 101, 102]
    recs = r1.per_episode_records()
    assert [r["reward"] for r in recs] == r1.episode_rewards
    assert [r["length"] for r in recs] == r1.episode_lengths
    assert [r["seed"] for r in recs] == r1.episode_seeds
    assert [r["episode_index"] for r in recs] == [0, 1, 2]


def test_replay_buffer_diagnostics_snapshot_has_required_fields() -> None:
    buf = _fill_buffer(seed=0, n=20)
    snap = buf.diagnostics_snapshot()
    for key in [
        "buffer_capacity", "buffer_size", "buffer_occupancy_fraction", "buffer_position",
        "terminal_fraction", "truncated_fraction", "done_fraction", "reward_mean", "reward_std",
        "transition_age_oldest_steps", "transition_age_newest_steps", "transition_age_mean_steps",
    ]:
        assert key in snap
    assert snap["buffer_capacity"] == 100
    assert snap["buffer_size"] == 20
    assert 0.0 <= float(snap["terminal_fraction"]) <= 1.0
    assert 0.0 <= float(snap["truncated_fraction"]) <= 1.0
    assert int(snap["transition_age_newest_steps"]) == 0
    assert int(snap["transition_age_oldest_steps"]) == 19


def test_replay_buffer_snapshot_does_not_consume_rng() -> None:
    buf = _fill_buffer(seed=0, n=30)
    rng_before = copy.deepcopy(buf._rng.bit_generator.state)
    _ = buf.diagnostics_snapshot()
    assert buf._rng.bit_generator.state == rng_before


def test_train_dqn_instrumentation_writes_schema_files(tmp_path: Path) -> None:
    cfg = {
        "project": {"name": "cartpole-dqn", "env_id": "CartPole-v1", "seed": 42},
        "environment": {"env_id": "CartPole-v1", "max_episode_steps": 500},
        "agent": {"gamma": 0.99, "learning_rate": 0.001, "batch_size": 16, "hidden_dims": [16, 16], "activation": "relu", "target_update_steps": 20, "tau": None, "max_grad_norm": 10.0},
        "replay_buffer": {"capacity": 200, "min_size": 16},
        "exploration": {"epsilon_start": 1.0, "epsilon_end": 0.05, "epsilon_decay_steps": 20, "epsilon_decay_mode": "episode"},
        "training": {"num_episodes": 3, "max_steps_per_episode": 30, "eval_every_episodes": 2, "eval_episodes": 2, "save_every_episodes": 3, "log_every_episodes": 1000, "device": "cpu", "checkpoint_dir": str(tmp_path / "ckpts"), "results_dir": str(tmp_path / "res")},
        "evaluation": {"episodes": 2, "epsilon": 0.0},
        "instrumentation": {
            "enabled": True,
            "output_dir": str(tmp_path / "instr"),
            "run_name": "smoke",
            "log_interval_updates": 1,
            "log_interval_episodes": 1,
            "save_update_records": True,
            "save_episode_summaries": True,
            "save_target_sync_events": True,
            "save_eval_episode_records": True,
        },
    }
    summary = train_dqn(cfg)
    instr_dir = tmp_path / "instr" / "smoke"
    assert (instr_dir / "instrumentation_manifest.json").exists()
    assert (instr_dir / "update_records.jsonl").exists()
    assert (instr_dir / "episode_summaries.jsonl").exists()
    assert (instr_dir / "eval_episode_records.jsonl").exists()
    # target sync events may or may not exist depending on step count; manifest always exists.
    manifest = load_json(instr_dir / "instrumentation_manifest.json")
    assert manifest["config"]["enabled"] is True
    assert "metric_sampling" in manifest
    assert summary["instrumentation"]["enabled"] is True
    # per-update records should include required diagnostic fields
    first_update = (instr_dir / "update_records.jsonl").read_text().strip().splitlines()[0]
    import json
    rec = json.loads(first_update)
    for key in ["q_mean", "q_std", "q_min", "q_max", "target_mean", "target_std", "target_min", "target_max",
                "next_q_max_mean", "td_error_mean", "td_error_abs_mean", "td_error_std", "td_error_mse",
                "grad_norm_before_clip", "grad_norm_after_clip", "grad_clipped", "grad_nonfinite",
                "buffer_size", "buffer_capacity", "terminal_fraction", "truncated_fraction", "env_step", "episode"]:
        assert key in rec
    # eval episode records include seeds and rewards
    eval_rec = json.loads((instr_dir / "eval_episode_records.jsonl").read_text().strip().splitlines()[0])
    assert {"training_episode", "global_step", "episode_index", "seed", "reward", "length"}.issubset(eval_rec.keys())


def test_train_dqn_default_without_instrumentation_still_works(tmp_path: Path) -> None:
    cfg = {
        "project": {"name": "cartpole-dqn", "env_id": "CartPole-v1", "seed": 7},
        "environment": {"env_id": "CartPole-v1", "max_episode_steps": 500},
        "agent": {"gamma": 0.99, "learning_rate": 0.001, "batch_size": 16, "hidden_dims": [16, 16], "activation": "relu", "target_update_steps": 20, "tau": None, "max_grad_norm": 10.0},
        "replay_buffer": {"capacity": 200, "min_size": 16},
        "exploration": {"epsilon_start": 1.0, "epsilon_end": 0.05, "epsilon_decay_steps": 20, "epsilon_decay_mode": "episode"},
        "training": {"num_episodes": 2, "max_steps_per_episode": 20, "eval_every_episodes": 1, "eval_episodes": 1, "save_every_episodes": 2, "log_every_episodes": 1000, "device": "cpu", "checkpoint_dir": str(tmp_path / "ckpts"), "results_dir": str(tmp_path / "res")},
        "evaluation": {"episodes": 1, "epsilon": 0.0},
        # no instrumentation key
    }
    summary = train_dqn(cfg)
    assert summary["instrumentation"]["enabled"] is False
    assert "mean_q_value" in summary["history"]  # additive history keys
    assert len(summary["history"]["eval_episode_rewards"]) == len(summary["history"]["eval_episode"])


def test_checkpoint_round_trip_after_instrumentation_changes(tmp_path: Path) -> None:
    torch.manual_seed(0)
    agent = _make_agent(seed=0)
    buf = _fill_buffer(seed=0, n=20)
    for _ in range(3):
        agent.update(buf, return_diagnostics=True)
    x = torch.randn(4, 4)
    agent.online_net.eval()
    agent.target_net.eval()
    with torch.no_grad():
        before = agent.online_net(x).clone()
    ckpt = tmp_path / "ckpt.pt"
    save_checkpoint(ckpt, agent=agent, replay_buffer=buf, episode=1, global_step=30, epsilon=0.5, config={"a": 1})
    torch.manual_seed(999)
    agent2 = _make_agent(seed=999)
    buf2 = ReplayBuffer(capacity=100, seed=999)
    payload = load_checkpoint(ckpt, agent=agent2, replay_buffer=buf2, map_location="cpu", restore_rng=False)
    agent2.online_net.eval()
    with torch.no_grad():
        after = agent2.online_net(x)
    assert torch.allclose(before, after)
    assert payload["episode"] == 1
