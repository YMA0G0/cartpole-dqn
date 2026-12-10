"""Phase 11 Track B (extended budget) gate tests. Smoke runs use tmp dirs only."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest
import torch

from cartpole_dqn.agent import DQNAgent
from cartpole_dqn.checkpoint import load_checkpoint
from cartpole_dqn.utils import load_yaml

REPO = Path(__file__).resolve().parents[1]
BASE10C = REPO / "experiments/raw/phase10/baseline_seed42/config_used.yaml"

spec = importlib.util.spec_from_file_location("run_phase11_extended", REPO / "scripts" / "run_phase11_extended.py")
mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
spec.loader.exec_module(mod)  # type: ignore[union-attr]

linear_epsilon = mod.linear_epsilon
run_one = mod.run_one
EPS_START = mod.EPSILON_START
EPS_END = mod.EPSILON_END
EPS_DECAY = mod.EPSILON_DECAY_STEPS


# ---- epsilon schedule ----
def test_epsilon_endpoints_and_floor() -> None:
    assert linear_epsilon(0) == pytest.approx(1.0)
    assert linear_epsilon(10000) == pytest.approx(0.55)
    assert linear_epsilon(19999) == pytest.approx(0.100045)
    assert linear_epsilon(20000) == pytest.approx(0.1)   # exactly at declared step
    assert linear_epsilon(20001) == pytest.approx(0.1)
    assert linear_epsilon(99999) == pytest.approx(0.1)
    assert linear_epsilon(500000) == pytest.approx(0.1)
    assert (EPS_START, EPS_END, EPS_DECAY) == (1.0, 0.1, 20000)


def test_epsilon_monotonic_nonincreasing_and_linear() -> None:
    vals = [linear_epsilon(t) for t in range(0, 30000)]
    assert all(b <= a + 1e-12 for a, b in zip(vals, vals[1:], strict=False))
    assert all(b >= 0.1 - 1e-12 for b in vals)
    assert linear_epsilon(5000) == pytest.approx(1.0 + (0.1 - 1.0) * 5000 / 20000)
    assert all(0.1 - 1e-12 <= v <= 1.0 + 1e-12 for v in vals)


# ---- configuration fidelity ----
def test_only_declared_differences_vs_phase10c() -> None:
    if not BASE10C.exists() or not (REPO / "experiments/raw/phase11_extended/configs").exists():
        pytest.skip("local Phase 10C / Track B configs not published (see README)")
    base = load_yaml(BASE10C)
    gen = list((REPO / "experiments/raw/phase11_extended").glob("configs/config_b1ext_seed*.yaml"))
    assert len(gen) == 3, f"expected 3 generated configs, found {len(gen)}"

    def flat(d, p=""):
        o = {}
        for k, v in (d or {}).items():
            if isinstance(v, dict):
                o.update(flat(v, f"{p}{k}."))
            else:
                o[f"{p}{k}"] = v
        return o

    F = flat(base)
    F["project.seed"] = 42  # normalize seed for diff check
    for cp in gen:
        o = flat(load_yaml(cp))
        o["project.seed"] = 42
        # restrict diff to learning-param keys; paths/protocol keys are not learning params
        protected = [
            "agent.gamma", "agent.learning_rate", "agent.batch_size", "agent.hidden_dims",
            "agent.activation", "agent.target_update_steps", "agent.tau", "agent.max_grad_norm",
            "agent.initialization", "agent.double_dqn", "replay_buffer.capacity", "replay_buffer.min_size",
            "training.max_steps_per_episode", "environment.env_id",
        ]
        for k in protected:
            base_val = F.get(k)
            got = o.get(k)
            if k == "agent.initialization":
                base_val = base_val or "default"
            if k == "agent.double_dqn":
                base_val = base_val or False
            if k == "agent.tau":
                assert got is None, cp
            elif k in ("agent.initialization", "agent.double_dqn"):
                assert got in (None, base_val) or got == base_val, (k, got, base_val)
            else:
                assert got == base_val, (k, got, base_val, cp)
        assert o["training.max_env_steps"] == 100000
        assert o["training.eval_every_steps"] == 10000
        assert o["training.eval_episodes"] == 100


def test_100k_termination_and_protocol() -> None:
    cfg = {
        "project": {"name": "cartpole-dqn", "env_id": "CartPole-v1", "seed": 42},
        "environment": {"env_id": "CartPole-v1", "max_episode_steps": 500},
        "agent": {"gamma": 0.99, "learning_rate": 0.001, "batch_size": 16, "hidden_dims": [32, 32],
                  "activation": "relu", "target_update_steps": 500, "tau": None, "max_grad_norm": 10.0,
                  "initialization": "default", "double_dqn": False},
        "replay_buffer": {"capacity": 500, "min_size": 32},
        "training": {"max_env_steps": 300, "eval_every_steps": 150, "eval_episodes": 2,
                     "max_steps_per_episode": 500, "device": "cpu"},
        "phase11_extended": {"arm": "B1ext", "seed": 42, "smoke": True,
                             "epsilon_start": EPS_START, "epsilon_end": EPS_END,
                             "epsilon_decay_steps": EPS_DECAY},
    }
    out_tmp = None
    import tempfile  # noqa: PLC0415
    with tempfile.TemporaryDirectory() as tmp:
        out_tmp = Path(tmp) / "smoke"
        summary = run_one(cfg, out_tmp)
        assert summary["total_env_steps"] == 300
        assert len(summary["eval_curve"]) == 2
        assert summary["eval_curve"][0]["global_step"] == 150
        n_eval = sum(1 for _ in (out_tmp / "eval_records.jsonl").open())
        assert n_eval == 4
        # checkpoint loads; agent config shows NO extra interventions
        payload = torch.load(out_tmp / "checkpoints" / "best.pt", map_location="cpu", weights_only=False)
        acfg = payload["agent"]["config"]
        assert acfg["initialization"] == "default"
        assert acfg["double_dqn"] is False
        assert acfg["tau"] is None
        fresh = DQNAgent(state_dim=4, action_dim=2, hidden_dims=(32, 32), device="cpu", seed=1)
        load_checkpoint(out_tmp / "checkpoints" / "best.pt", agent=fresh, restore_rng=False)
        assert fresh.online_net(torch.zeros(2, 4)).shape == (2, 2)
        assert payload["config"]["agent"]["hidden_dims"] == [32, 32]
        # recorded eval seeds
        rec = [json.loads(line) for line in (out_tmp / "eval_records.jsonl").open()][:2]
        assert [r["seed"] for r in rec] == [100000, 100001]


def test_epsilon_used_is_linear_step_based_in_smoke(tmp_path: Path) -> None:
    """Prove the per-step epsilon consumed equals linear_epsilon(global_step)."""
    captured: list[float] = []
    orig_select = DQNAgent.select_action
    def spy(self, state, *, epsilon, greedy=False):  # noqa: ANN001, ANN202
        captured.append(float(epsilon))
        return orig_select(self, state, epsilon=epsilon, greedy=greedy)
    DQNAgent.select_action = spy  # type: ignore[assignment]
    try:
        cfg = {"project": {"seed": 7}, "agent": {"hidden_dims": [8, 8], "batch_size": 8,
               "initialization": "default", "double_dqn": False, "tau": None},
               "replay_buffer": {"capacity": 100, "min_size": 10000},
               "training": {"max_env_steps": 50, "eval_every_steps": 1000, "eval_episodes": 1,
                            "max_steps_per_episode": 500},
               "phase11_extended": {"epsilon_start": 1.0, "epsilon_end": 0.1, "epsilon_decay_steps": 20000}}
        run_one(cfg, tmp_path / "eps_smoke")
    finally:
        DQNAgent.select_action = orig_select  # type: ignore[assignment]
    expected = [linear_epsilon(t, start=1.0, end=0.1, decay_steps=20000) for t in range(50)]
    assert len(captured) == len(expected)
    assert all(a == pytest.approx(b, abs=1e-12) for a, b in zip(captured, expected, strict=False))
    assert captured[0] == 1.0
    assert captured[-1] < captured[0]            # epsilon decreased
    assert captured[-1] == pytest.approx(1.0 - 0.9 * 49 / 20000, abs=1e-12)


def test_config_manifest_hashes() -> None:
    root = REPO / "experiments/raw/phase11_extended"
    man_path = root / "config_manifest.json"
    if not man_path.exists():
        pytest.skip("local Track B config manifest not published (see README)")
    man = json.loads(man_path.read_text())
    def ch(cfg: dict) -> str:
        return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()
    for run in man["runs"]:
        cfg = load_yaml(run["config"])
        assert run["config_sha256"] == ch(cfg), run["config"]
