"""Experiment sweeps and architecture comparison (Phase 7).

Design principles:
- Every declared sweep parameter is applied to the executed config.
- Raw per-seed results are saved.
- Aggregate stats (mean/std) are computed from measured runs.
- Failed/incomplete runs are recorded, not hidden.
"""

from __future__ import annotations

import copy
import itertools
import time
from pathlib import Path
from typing import Any

import numpy as np

from cartpole_dqn.network import PRESET_ARCHITECTURES
from cartpole_dqn.trainer import train_dqn
from cartpole_dqn.utils import ensure_dir, load_yaml, save_json, save_yaml, utc_now_iso


def _deep_update(base: dict[str, Any], updates: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in updates.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_update(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _mean_std(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"mean": None, "std": None}
    arr = np.asarray(values, dtype=np.float64)
    return {"mean": float(arr.mean()), "std": float(arr.std(ddof=0))}


def _convergence_episode(eval_episodes: list[int], eval_means: list[float], *, threshold: float, window: int) -> int | None:
    """Return first eval episode where a trailing window mean >= threshold. None if never reached."""
    if not eval_episodes or not eval_means:
        return None
    # Evaluate on eval points in order; use trailing window over eval means (simple, documented).
    for i in range(len(eval_means)):
        start = max(0, i - window + 1)
        window_vals = eval_means[start : i + 1]
        if len(window_vals) == window and float(np.mean(window_vals)) >= threshold:
            return int(eval_episodes[i])
    return None


def run_single_experiment(config: dict[str, Any], *, run_dir: str | Path) -> dict[str, Any]:
    """Run one training+evaluation experiment and save raw summary."""
    run_path = ensure_dir(run_dir)
    cfg = copy.deepcopy(config)
    cfg.setdefault("training", {})
    cfg["training"]["results_dir"] = str(run_path)
    cfg["training"]["checkpoint_dir"] = str(run_path / "checkpoints")
    save_yaml(cfg, run_path / "config.yaml")

    started = time.time()
    status = "completed"
    error = None
    summary: dict[str, Any] | None = None
    try:
        summary = train_dqn(cfg)
    except Exception as e:  # noqa: BLE001
        status = "failed"
        error = f"{type(e).__name__}: {e}"
    elapsed = time.time() - started

    result: dict[str, Any] = {
        "status": status,
        "error": error,
        "run_dir": str(run_path),
        "duration_seconds": elapsed,
        "config": cfg,
        "timestamp_utc": utc_now_iso(),
    }
    if summary is not None:
        hist = summary.get("history", {})
        eval_means = [float(x) for x in hist.get("eval_mean_reward", [])]
        eval_eps = [int(x) for x in hist.get("eval_episode", [])]
        conv_cfg = cfg.get("convergence", {})
        threshold = float(conv_cfg.get("threshold_mean_reward", 475.0))
        window = int(conv_cfg.get("window_episodes", 5))
        result.update(
            {
                "final_eval_mean_reward": summary.get("final_eval_mean_reward"),
                "best_eval_mean_reward": summary.get("best_eval_mean_reward"),
                "total_env_steps": summary.get("total_env_steps"),
                "num_parameters": summary.get("num_parameters"),
                "convergence_episode": _convergence_episode(eval_eps, eval_means, threshold=threshold, window=window),
                "convergence_threshold": threshold,
                "convergence_window_evals": window,
                "eval_episodes": eval_eps,
                "eval_mean_rewards": eval_means,
            }
        )
        save_json(summary, run_path / "train_summary.json")
    save_json(result, run_path / "result.json")
    return result


def aggregate_runs(runs: list[dict[str, Any]]) -> dict[str, Any]:
    completed = [r for r in runs if r.get("status") == "completed"]
    metric_keys = ["final_eval_mean_reward", "best_eval_mean_reward", "total_env_steps", "duration_seconds"]
    agg: dict[str, Any] = {
        "n_runs": len(runs),
        "n_completed": len(completed),
        "n_failed": len(runs) - len(completed),
    }
    for key in metric_keys:
        vals = [float(r[key]) for r in completed if r.get(key) is not None]
        agg[key] = _mean_std(vals)
    conv = [r.get("convergence_episode") for r in completed]
    reached = [int(c) for c in conv if c is not None]
    agg["convergence_episode"] = {
        "n_reached": len(reached),
        "n_not_reached": len(completed) - len(reached),
        "mean": float(np.mean(reached)) if reached else None,
        "std": float(np.std(reached)) if reached else None,
        "values": conv,
    }
    return agg


def run_hyperparameter_sweep(
    sweep_config_path: str | Path = "configs/sweep.yaml",
    *,
    max_runs: int | None = None,
) -> dict[str, Any]:
    """Run hyperparameter sweep defined in configs/sweep.yaml.

    Every declared sweep parameter is applied to the config used for training.
    """
    sweep_cfg = load_yaml(sweep_config_path)
    base = load_yaml(sweep_cfg.get("base_config", "configs/base.yaml"))
    sweep = sweep_cfg.get("sweep", {})
    seeds = [int(s) for s in sweep_cfg.get("seeds", [42, 123, 456])]
    lrs = [float(x) for x in sweep.get("learning_rates", [base["agent"]["learning_rate"]])]
    hidden_dims_list = [list(map(int, x)) for x in sweep.get("hidden_dims", [base["agent"]["hidden_dims"]])]
    buffer_sizes = [int(x) for x in sweep.get("buffer_sizes", [base["replay_buffer"]["capacity"]])]

    # Convergence settings carried into each run config (used by run_single_experiment).
    convergence = sweep_cfg.get("convergence", {"threshold_mean_reward": 475.0, "window_episodes": 5})

    combos = list(itertools.product(lrs, hidden_dims_list, buffer_sizes, seeds))
    if max_runs is not None:
        combos = combos[:max_runs]

    run_records: list[dict[str, Any]] = []
    stamp = time.strftime("%Y%m%d_%H%M%S")
    root = ensure_dir(Path("experiments/raw/phase7_sweep") / stamp)
    save_yaml({"sweep_config": sweep_cfg, "n_runs": len(combos)}, root / "sweep_manifest.yaml")

    for idx, (lr, hidden_dims, buffer_size, seed) in enumerate(combos, start=1):
        cfg = copy.deepcopy(base)
        cfg.setdefault("project", {})["seed"] = seed
        cfg.setdefault("agent", {})["learning_rate"] = lr
        cfg["agent"]["hidden_dims"] = list(hidden_dims)
        cfg.setdefault("replay_buffer", {})["capacity"] = buffer_size
        # keep min_size sensible relative to buffer
        min_size = int(cfg["replay_buffer"].get("min_size", 1000))
        cfg["replay_buffer"]["min_size"] = min(min_size, max(32, buffer_size // 10))
        cfg["convergence"] = convergence
        # name run
        hd = "x".join(str(x) for x in hidden_dims)
        run_name = f"lr{lr:g}_hd{hd}_buf{buffer_size}_seed{seed}"
        cfg.setdefault("training", {})["run_name"] = run_name

        print(f"[sweep {idx}/{len(combos)}] {run_name}")
        record = run_single_experiment(cfg, run_dir=root / run_name)
        record.update({"learning_rate": lr, "hidden_dims": list(hidden_dims), "buffer_size": buffer_size, "seed": seed, "run_name": run_name})
        run_records.append(record)
        save_json(run_records, root / "sweep_results_partial.json")

    # aggregate by config (without seed)
    groups: dict[str, list[dict[str, Any]]] = {}
    for r in run_records:
        key = f"lr={r['learning_rate']}_hd={'x'.join(map(str,r['hidden_dims']))}_buf={r['buffer_size']}"
        groups.setdefault(key, []).append(r)
    aggregates = {k: {"config_key": k, **aggregate_runs(v), "runs": v} for k, v in groups.items()}

    report = {
        "timestamp_utc": utc_now_iso(),
        "sweep_config_path": str(sweep_config_path),
        "n_runs": len(run_records),
        "n_completed": sum(1 for r in run_records if r["status"] == "completed"),
        "n_failed": sum(1 for r in run_records if r["status"] != "completed"),
        "runs": run_records,
        "aggregates": aggregates,
    }
    save_json(report, root / "sweep_results.json")
    return report


def run_architecture_comparison(
    sweep_config_path: str | Path = "configs/sweep.yaml",
    *,
    max_runs: int | None = None,
) -> dict[str, Any]:
    """Compare shallow/deep/wide architectures under controlled settings."""
    sweep_cfg = load_yaml(sweep_config_path)
    base = load_yaml(sweep_cfg.get("base_config", "configs/base.yaml"))
    arch_cfg = sweep_cfg.get("architecture_comparison", {})
    arch_names = [str(x) for x in arch_cfg.get("architectures", ["shallow", "deep", "wide"])]
    seeds = [int(s) for s in arch_cfg.get("seeds", [42, 123, 456])]
    control = arch_cfg.get("control", {})
    convergence = sweep_cfg.get("convergence", {"threshold_mean_reward": 475.0, "window_episodes": 5})

    combos = list(itertools.product(arch_names, seeds))
    if max_runs is not None:
        combos = combos[:max_runs]

    stamp = time.strftime("%Y%m%d_%H%M%S")
    root = ensure_dir(Path("experiments/raw/phase7_arch_comparison") / stamp)
    save_yaml({"sweep_config": sweep_cfg, "n_runs": len(combos)}, root / "comparison_manifest.yaml")

    run_records: list[dict[str, Any]] = []
    for idx, (arch_name, seed) in enumerate(combos, start=1):
        if arch_name not in PRESET_ARCHITECTURES:
            raise KeyError(f"Unknown architecture preset: {arch_name}")
        preset = PRESET_ARCHITECTURES[arch_name]
        cfg = copy.deepcopy(base)
        cfg.setdefault("project", {})["seed"] = seed
        cfg.setdefault("agent", {})["hidden_dims"] = list(preset.hidden_dims)
        cfg["agent"]["activation"] = preset.activation
        # controlled settings
        for k in ["learning_rate", "batch_size", "gamma", "target_update_steps", "tau", "max_grad_norm"]:
            if k in control:
                cfg["agent"][k] = control[k]
        if "buffer_size" in control:
            cfg.setdefault("replay_buffer", {})["capacity"] = int(control["buffer_size"])
            min_size = int(cfg["replay_buffer"].get("min_size", 1000))
            cfg["replay_buffer"]["min_size"] = min(min_size, max(32, int(control["buffer_size"]) // 10))
        if "num_episodes" in control:
            cfg.setdefault("training", {})["num_episodes"] = int(control["num_episodes"])
        cfg["convergence"] = convergence

        run_name = f"arch_{arch_name}_seed{seed}"
        cfg.setdefault("training", {})["run_name"] = run_name
        print(f"[arch {idx}/{len(combos)}] {run_name}")
        record = run_single_experiment(cfg, run_dir=root / run_name)
        record.update({"architecture": arch_name, "hidden_dims": list(preset.hidden_dims), "seed": seed, "run_name": run_name})
        run_records.append(record)
        save_json(run_records, root / "comparison_results_partial.json")

    groups: dict[str, list[dict[str, Any]]] = {}
    for r in run_records:
        groups.setdefault(str(r["architecture"]), []).append(r)
    aggregates = {k: {"architecture": k, **aggregate_runs(v), "runs": v} for k, v in groups.items()}

    report = {
        "timestamp_utc": utc_now_iso(),
        "sweep_config_path": str(sweep_config_path),
        "n_runs": len(run_records),
        "n_completed": sum(1 for r in run_records if r["status"] == "completed"),
        "n_failed": sum(1 for r in run_records if r["status"] != "completed"),
        "control": control,
        "runs": run_records,
        "aggregates": aggregates,
    }
    save_json(report, root / "architecture_comparison.json")
    return report
