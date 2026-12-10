"""Visualization and policy analysis (Phase 6).

All plots are generated from saved experiment data / loaded checkpoints.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch

from cartpole_dqn.agent import DQNAgent
from cartpole_dqn.environment import make_env, reset_env, step_env
from cartpole_dqn.utils import ensure_dir


def _save(fig: plt.Figure, path: str | Path) -> Path:
    p = Path(path)
    ensure_dir(p.parent)
    layout_engine = fig.get_layout_engine()
    engine_name = type(layout_engine).__name__.lower() if layout_engine is not None else ""
    # Avoid switching engines (constrained layout figures raise if tight_layout is forced).
    if "constrained" not in engine_name and "tight" not in engine_name:
        try:
            fig.tight_layout()
        except Exception:
            pass
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return p


def moving_average(values: list[float] | np.ndarray, window: int = 20) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if window <= 1:
        return arr
    if len(arr) == 0:
        return arr
    w = min(window, len(arr))
    kernel = np.ones(w, dtype=np.float64) / w
    # "valid" then pad left to keep same length for plotting convenience
    ma = np.convolve(arr, kernel, mode="valid")
    pad = np.full(w - 1, ma[0] if len(ma) else np.nan)
    return np.concatenate([pad, ma])


def plot_learning_curves(history: dict[str, Any], *, out_dir: str | Path, prefix: str = "phase4") -> list[Path]:
    """Generate learning-curve figures from training history dict."""
    out = Path(out_dir)
    ensure_dir(out)
    paths: list[Path] = []

    episodes = np.asarray(history.get("episode", []), dtype=np.int32)
    rewards = np.asarray(history.get("episode_reward", []), dtype=np.float64)
    lengths = np.asarray(history.get("episode_length", []), dtype=np.float64)
    epsilons = np.asarray(history.get("epsilon", []), dtype=np.float64)
    losses = np.asarray(history.get("mean_loss", []), dtype=np.float64)
    eval_eps = np.asarray(history.get("eval_episode", []), dtype=np.int32)
    eval_means = np.asarray(history.get("eval_mean_reward", []), dtype=np.float64)
    eval_stds = np.asarray(history.get("eval_std_reward", []), dtype=np.float64)

    # 1. Reward curve
    fig, ax = plt.subplots(figsize=(9, 4.5))
    if len(episodes):
        ax.plot(episodes, rewards, alpha=0.3, label="Episode reward", color="tab:blue")
        ax.plot(episodes, moving_average(rewards, 20), label="Moving avg (20 eps)", color="tab:blue", linewidth=2)
    if len(eval_eps):
        ax.plot(eval_eps, eval_means, marker="o", markersize=3, label="Eval mean reward", color="tab:orange")
        if len(eval_stds) == len(eval_means):
            ax.fill_between(eval_eps, eval_means - eval_stds, eval_means + eval_stds, alpha=0.2, color="tab:orange")
    ax.axhline(475, color="gray", linestyle="--", linewidth=1, label="Solved threshold (475)")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Reward (return)")
    ax.set_title("CartPole-v1 DQN: Episode and Evaluation Rewards")
    ax.legend(loc="best", fontsize=8)
    ax.grid(True, alpha=0.25)
    paths.append(_save(fig, out / f"{prefix}_rewards.png"))

    # 2. Episode length
    fig, ax = plt.subplots(figsize=(9, 4))
    if len(episodes):
        ax.plot(episodes, lengths, alpha=0.3, label="Episode length", color="tab:green")
        ax.plot(episodes, moving_average(lengths, 20), label="Moving avg (20 eps)", color="tab:green", linewidth=2)
    ax.set_xlabel("Episode")
    ax.set_ylabel("Steps")
    ax.set_title("CartPole-v1 DQN: Episode Length")
    ax.legend(loc="best", fontsize=8)
    ax.grid(True, alpha=0.25)
    paths.append(_save(fig, out / f"{prefix}_episode_length.png"))

    # 3. Loss
    fig, ax = plt.subplots(figsize=(9, 4))
    if len(episodes):
        valid = ~np.isnan(losses)
        ax.plot(episodes[valid], losses[valid], alpha=0.35, label="Mean TD loss per episode", color="tab:red")
        if valid.sum() > 0:
            ma = moving_average(losses[valid], 20)
            ax.plot(episodes[valid], ma, label="Moving avg (20 eps)", color="tab:red", linewidth=2)
    ax.set_xlabel("Episode")
    ax.set_ylabel("MSE TD loss")
    ax.set_title("CartPole-v1 DQN: Training Loss")
    ax.legend(loc="best", fontsize=8)
    ax.grid(True, alpha=0.25)
    paths.append(_save(fig, out / f"{prefix}_loss.png"))

    # 4. Epsilon
    fig, ax = plt.subplots(figsize=(9, 3.5))
    if len(episodes):
        ax.plot(episodes, epsilons, color="tab:purple", linewidth=2, label="Epsilon")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Epsilon")
    ax.set_title("CartPole-v1 DQN: Epsilon Decay Schedule")
    ax.legend(loc="best", fontsize=8)
    ax.grid(True, alpha=0.25)
    paths.append(_save(fig, out / f"{prefix}_epsilon.png"))

    # 5. Combined overview
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    ax = axes[0, 0]
    if len(episodes):
        ax.plot(episodes, rewards, alpha=0.25, color="tab:blue")
        ax.plot(episodes, moving_average(rewards, 20), color="tab:blue", linewidth=2, label="MA(20)")
    if len(eval_eps):
        ax.plot(eval_eps, eval_means, "o-", markersize=2.5, color="tab:orange", label="Eval")
    ax.set_title("Reward")
    ax.set_xlabel("Episode")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.2)

    ax = axes[0, 1]
    if len(episodes):
        valid = ~np.isnan(losses)
        if valid.sum() > 0:
            ax.plot(episodes[valid], losses[valid], alpha=0.25, color="tab:red")
            ax.plot(episodes[valid], moving_average(losses[valid], 20), color="tab:red", linewidth=2)
    ax.set_title("TD Loss")
    ax.set_xlabel("Episode")
    ax.grid(True, alpha=0.2)

    ax = axes[1, 0]
    if len(episodes):
        ax.plot(episodes, lengths, alpha=0.25, color="tab:green")
        ax.plot(episodes, moving_average(lengths, 20), color="tab:green", linewidth=2)
    ax.set_title("Episode Length")
    ax.set_xlabel("Episode")
    ax.grid(True, alpha=0.2)

    ax = axes[1, 1]
    if len(episodes):
        ax.plot(episodes, epsilons, color="tab:purple", linewidth=2)
    ax.set_title("Epsilon")
    ax.set_xlabel("Episode")
    ax.grid(True, alpha=0.2)

    fig.suptitle("CartPole-v1 DQN Training Overview", fontsize=12)
    paths.append(_save(fig, out / f"{prefix}_overview.png"))

    return paths


def plot_policy_heatmap(
    agent: DQNAgent,
    *,
    out_path: str | Path,
    velocity_slices: list[tuple[float, float]] | None = None,
    pos_range: tuple[float, float] = (-2.4, 2.4),
    angle_range: tuple[float, float] = (-0.2095, 0.2095),  # ~12 degrees
    grid_size: int = 80,
) -> Path:
    """Plot policy action (argmax Q) over cart position x pole angle for velocity slices.

    CartPole state: [cart_position, cart_velocity, pole_angle, pole_angular_velocity].
    A 2D heatmap is a conditional slice of the 4D policy; velocity_slices must be documented.
    """
    if velocity_slices is None:
        velocity_slices = [(-1.0, -1.0), (0.0, 0.0), (1.0, 1.0)]

    positions = np.linspace(pos_range[0], pos_range[1], grid_size)
    angles = np.linspace(angle_range[0], angle_range[1], grid_size)
    X, Y = np.meshgrid(positions, angles)  # X=position, Y=angle

    n = len(velocity_slices)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4.2), constrained_layout=True)
    if n == 1:
        axes = [axes]

    last_im = None
    for ax, (cart_vel, pole_vel) in zip(axes, velocity_slices, strict=True):
        states = np.stack(
            [X.ravel(), np.full(X.size, cart_vel), Y.ravel(), np.full(X.size, pole_vel)],
            axis=1,
        ).astype(np.float32)
        with torch.no_grad():
            q = agent.online_net(torch.as_tensor(states, device=agent.device))
            actions = q.argmax(dim=1).cpu().numpy().reshape(X.shape)
            # Q-margin (confidence proxy, not probability)
            margin = (q.max(dim=1).values - q.min(dim=1).values).cpu().numpy().reshape(X.shape)

        # show action regions
        cmap = plt.get_cmap("coolwarm", 2)
        last_im = ax.imshow(
            actions,
            origin="lower",
            extent=[pos_range[0], pos_range[1], angle_range[0], angle_range[1]],
            aspect="auto",
            cmap=cmap,
            vmin=0,
            vmax=1,
            alpha=0.85,
        )
        # overlay margin contours
        cs = ax.contour(X, Y, margin, levels=6, colors="k", linewidths=0.5, alpha=0.4)
        ax.clabel(cs, inline=True, fontsize=6, fmt="%.2f")
        ax.set_title(f"v={cart_vel:+.1f}, ω={pole_vel:+.1f}")
        ax.set_xlabel("Cart position (x)")
        ax.set_ylabel("Pole angle (rad)")
        ax.axvline(0, color="k", linewidth=0.5, alpha=0.3)
        ax.axhline(0, color="k", linewidth=0.5, alpha=0.3)

    cbar = fig.colorbar(last_im, ax=axes, ticks=[0.25, 0.75], shrink=0.9)
    cbar.ax.set_yticklabels(["Left (0)", "Right (1)"])
    cbar.set_label("Greedy action (argmax Q)")
    fig.suptitle("DQN Policy Slices (2D slices of 4D state space; fixed cart/pole velocities)", fontsize=11)
    return _save(fig, out_path)


def plot_q_value_heatmap(
    agent: DQNAgent,
    *,
    out_path: str | Path,
    velocity_slices: list[tuple[float, float]] | None = None,
    pos_range: tuple[float, float] = (-2.4, 2.4),
    angle_range: tuple[float, float] = (-0.2095, 0.2095),
    grid_size: int = 80,
) -> Path:
    """Plot max Q-value over position/angle slices (value landscape)."""
    if velocity_slices is None:
        velocity_slices = [(-1.0, -1.0), (0.0, 0.0), (1.0, 1.0)]
    positions = np.linspace(pos_range[0], pos_range[1], grid_size)
    angles = np.linspace(angle_range[0], angle_range[1], grid_size)
    X, Y = np.meshgrid(positions, angles)

    n = len(velocity_slices)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4.2), constrained_layout=True)
    if n == 1:
        axes = [axes]

    last_im = None
    for ax, (cart_vel, pole_vel) in zip(axes, velocity_slices, strict=True):
        states = np.stack(
            [X.ravel(), np.full(X.size, cart_vel), Y.ravel(), np.full(X.size, pole_vel)],
            axis=1,
        ).astype(np.float32)
        with torch.no_grad():
            q = agent.online_net(torch.as_tensor(states, device=agent.device))
            max_q = q.max(dim=1).values.cpu().numpy().reshape(X.shape)
        last_im = ax.imshow(
            max_q,
            origin="lower",
            extent=[pos_range[0], pos_range[1], angle_range[0], angle_range[1]],
            aspect="auto",
            cmap="viridis",
        )
        ax.set_title(f"v={cart_vel:+.1f}, ω={pole_vel:+.1f}")
        ax.set_xlabel("Cart position (x)")
        ax.set_ylabel("Pole angle (rad)")
    fig.colorbar(last_im, ax=axes, shrink=0.9, label="max_a Q(s,a) (estimated return)")
    fig.suptitle("DQN Value Landscape Slices (not calibrated probability)", fontsize=11)
    return _save(fig, out_path)


def record_rollout_video(
    agent: DQNAgent,
    *,
    out_path: str | Path,
    env_id: str = "CartPole-v1",
    seed: int = 42,
    max_steps: int = 500,
    fps: int = 30,
    epsilon: float = 0.0,
) -> dict[str, Any]:
    """Record one greedy rollout as GIF/MP4 (depends on imageio backend availability)."""
    import imageio.v2 as imageio

    out = Path(out_path)
    ensure_dir(out.parent)
    env = make_env(env_id, seed=seed, render_mode="rgb_array")
    frames: list[np.ndarray] = []
    try:
        state, _ = reset_env(env, seed=seed)
        total_reward = 0.0
        steps = 0
        done = False
        while not done and steps < max_steps:
            frame = env.render()
            if frame is not None:
                frames.append(np.asarray(frame))
            action = agent.select_action(state, epsilon=epsilon, greedy=(epsilon == 0.0))
            state, reward, terminated, truncated, _ = step_env(env, action)
            total_reward += reward
            steps += 1
            done = terminated or truncated
        # capture final frame
        frame = env.render()
        if frame is not None:
            frames.append(np.asarray(frame))
    finally:
        env.close()

    if not frames:
        raise RuntimeError("No frames captured; rgb_array rendering unavailable?")

    # Save as GIF (widely supported). MP4 requires imageio-ffmpeg.
    if out.suffix.lower() == ".gif":
        imageio.mimsave(out, frames, fps=fps, loop=0)
    else:
        try:
            imageio.mimsave(out, frames, fps=fps)
        except Exception:
            # fallback to gif
            fallback = out.with_suffix(".gif")
            imageio.mimsave(fallback, frames, fps=fps, loop=0)
            out = fallback

    return {
        "path": str(out),
        "frames": len(frames),
        "fps": fps,
        "seed": seed,
        "total_reward": float(total_reward),
        "steps": int(steps),
        "env_id": env_id,
        "epsilon": float(epsilon),
    }
