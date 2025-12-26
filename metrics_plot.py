from pathlib import Path
from typing import Dict, Optional

import matplotlib.pyplot as plt
import numpy as np

from iddqn_env import GridWorldEnv


def kpis(path: np.ndarray, env: GridWorldEnv, runtime_sec: Optional[float] = None) -> Dict[str, float]:
    if len(path) < 2:
        base = {"apl": 0.0, "pcs": 0, "mpta_deg": 0.0, "mdtc": 0.0}
        if runtime_sec is not None:
            base["runtime_sec"] = runtime_sec
        return base
    diffs = np.diff(path, axis=0)
    step_lengths = np.linalg.norm(diffs, axis=1)
    apl = float(step_lengths.sum())

    pcs = 0
    mpta = 0.0
    for i in range(1, len(diffs)):
        if not np.allclose(diffs[i - 1], diffs[i]):
            pcs += 1
        v1 = diffs[i - 1]
        v2 = diffs[i]
        n1 = np.linalg.norm(v1)
        n2 = np.linalg.norm(v2)
        if n1 > 1e-6 and n2 > 1e-6:
            cosang = np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0)
            ang = float(np.degrees(np.arccos(cosang)))
            mpta = max(mpta, ang)

    oy, ox = np.nonzero(env.obstacle_map)
    obs_pts = np.stack([ox, oy], axis=1) if len(ox) else np.zeros((0, 2))
    mins = []
    for p in path:
        if len(obs_pts):
            mins.append(np.linalg.norm(obs_pts - p, axis=1).min())
    mdtc = float(min(mins)) if mins else float(env.sensor_range)

    out = {"apl": apl, "pcs": pcs, "mpta_deg": mpta, "mdtc": mdtc}
    if runtime_sec is not None:
        out["runtime_sec"] = runtime_sec
    return out


def plot_path(env: GridWorldEnv, path: np.ndarray, fname: Path, smooth: Optional[np.ndarray] = None):
    fname = Path(fname)
    fname.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(env.obstacle_map, cmap="Greys", origin="lower")
    ax.scatter(env.start[0], env.start[1], c="green", marker="o", s=80, label="start")
    ax.scatter(env.goal[0], env.goal[1], c="blue", marker="*", s=120, label="goal")
    ax.plot(path[:, 0], path[:, 1], c="red", lw=2, label="raw path")
    if smooth is not None:
        ax.plot(smooth[:, 0], smooth[:, 1], c="cyan", lw=2, label="bezier smooth")
    ax.set_xlim(-1, env.grid_size)
    ax.set_ylim(-1, env.grid_size)
    ax.set_title(fname.stem)
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(fname, dpi=200)
    plt.close(fig)


def plot_all_paths(env: GridWorldEnv, paths: Dict[str, np.ndarray], fname: Path):
    fname = Path(fname)
    fname.parent.mkdir(parents=True, exist_ok=True)

    colors = {
        "dqn": "red",
        "astar": "blue",
        "rrt": "green",
    }
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(env.obstacle_map, cmap="Greys", origin="lower")
    ax.scatter(env.start[0], env.start[1], c="black", marker="o", s=80, label="start")
    ax.scatter(env.goal[0], env.goal[1], c="black", marker="*", s=120, label="goal")
    for name, path in paths.items():
        if len(path) < 2:
            continue
        c = colors.get(name, None)
        ax.plot(path[:, 0], path[:, 1], lw=2, label=name, color=c)
    ax.set_xlim(-1, env.grid_size)
    ax.set_ylim(-1, env.grid_size)
    ax.set_title(fname.stem)
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(fname, dpi=200)
    plt.close(fig)


def plot_reward_curve(curves: Dict[str, np.ndarray], fname: Path):
    fname = Path(fname)
    fname.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7, 4))
    for name, vals in curves.items():
        if len(vals) == 0:
            continue
        ax.plot(vals, label=name)
    ax.set_xlabel("Episode")
    ax.set_ylabel("Reward")
    ax.set_title("Training reward")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(fname, dpi=200)
    plt.close(fig)
