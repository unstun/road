import argparse
import csv
import json
import os
import time
from pathlib import Path

import torch

from bezier import smooth_path
from drl_runner import rollout
from dqn_agent import DQNAgent
from iddqn_env import ACTION_DELTAS, GridWorldEnv
from maps import make_preset_map
from metrics_plot import kpis, plot_all_paths, plot_path
from planners import plan_astar, plan_rrt

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")


def run():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=str, required=True, help="Path to .pth saved by train.py")
    p.add_argument("--map", type=str, default=None, help="Map name (defaults to checkpoint metadata)")
    p.add_argument("--max-steps", type=int, default=200)
    p.add_argument("--out-dir", type=str, default=None)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--map-shape-scale", type=int, default=None, help="Override tetromino block scale (smaller=thinner obstacles)")
    p.add_argument("--map-base-density", type=float, default=None, help="Override target obstacle coverage (lower = sparser)")
    p.add_argument("--map-speckle-prob", type=float, default=None, help="Probability for tiny speckle noise (set 0 to remove)")
    p.add_argument("--compare-baselines", action="store_true", help="Re-run classical baselines (A*/RRT) at test time")
    p.add_argument("--rrt-iters", type=int, default=2000, help="Iterations for RRT baseline when comparing")
    args = p.parse_args()

    def _pick_latest(map_hint: str):
        roots = sorted(Path("outputs").glob("run_*"), key=lambda p: p.stat().st_mtime, reverse=True)
        for root in roots:
            candidates = []
            if map_hint:
                candidates = sorted(root.glob(f"{map_hint}_dqn*.pth"), key=lambda p: p.stat().st_mtime, reverse=True)
            if not candidates:
                candidates = sorted(root.glob("*_dqn*.pth"), key=lambda p: p.stat().st_mtime, reverse=True)
            if candidates:
                return candidates[0]
        return None

    ckpt_path = Path(args.checkpoint)
    if "<timestamp>" in ckpt_path.as_posix():
        latest = _pick_latest(args.map)
        if latest:
            ckpt_path = latest
    # 兼容用户传目录或重复路径片段的情况（如 outputs/run_x/outputs/run_x/file.pth）
    if not ckpt_path.exists():
        parts = ckpt_path.parts
        for i in range(len(parts)):
            cand = Path(*parts[i:])
            if cand.exists():
                ckpt_path = cand
                break
    if ckpt_path.is_dir():
        # 若传入目录，自动选择匹配的 checkpoint
        candidates = []
        if args.map:
            candidates = sorted(ckpt_path.glob(f"{args.map}_dqn*.pth"))
        if not candidates:
            candidates = sorted(ckpt_path.glob("*_dqn*.pth"))
        if not candidates:
            raise FileNotFoundError(f"No checkpoint found in directory: {ckpt_path}")
        ckpt_path = candidates[0]
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    out_root = Path(args.out_dir) if args.out_dir else Path("outputs") / f"test_{int(time.time())}"
    out_root.mkdir(parents=True, exist_ok=True)

    try:
        ckpt = torch.load(ckpt_path, map_location=args.device, weights_only=False)
    except TypeError:
        # 兼容旧版 torch 无 weights_only 参数
        ckpt = torch.load(ckpt_path, map_location=args.device)
    map_name = args.map or ckpt.get("map", "fixed1")
    grid_size = ckpt.get("grid_size", 30)
    obstacle_map, start, goal = make_preset_map(
        map_name,
        grid_size=grid_size,
        shape_scale=args.map_shape_scale,
        base_density=args.map_base_density,
        speckle_prob=args.map_speckle_prob,
    )
    env_kwargs = dict(
        grid_size=grid_size,
        obstacle_map=obstacle_map,
        start=start,
        goal=goal,
    )
    env = GridWorldEnv(**env_kwargs)

    agent_kwargs = {**ckpt["agent_kwargs"], "device": args.device}
    agent = DQNAgent(
        state_dim=len(env._get_state()),
        action_dim=len(ACTION_DELTAS),
        **agent_kwargs,
    )
    agent.online.load_state_dict(ckpt["agent_state_dict"])

    t0 = time.perf_counter()
    path = rollout(agent, env, max_steps=args.max_steps, explore=False)
    infer_t = time.perf_counter() - t0
    path_s = smooth_path(path, samples_per_curve=8)

    plot_path(env, path, out_root / f"{map_name}_dqn_path_raw.png")
    plot_path(env, path, out_root / f"{map_name}_dqn_path_smooth.png", smooth=path_s)

    dqn_raw = kpis(path, env, runtime_sec=infer_t)
    dqn_smooth = kpis(path_s, env, runtime_sec=infer_t)
    metrics = {
        "raw": dqn_raw,
        "smooth": dqn_smooth,
        "checkpoint": str(ckpt_path),
        "map": map_name,
        "episodes": ckpt.get("episodes", 0),
        "inference_time_sec": infer_t,
    }
    baselines = {}
    summary_rows = []
    all_paths = {"dqn": path}

    if args.compare_baselines:
        summary_rows.append(
            {
                "map": map_name,
                "method": "dqn",
                "apl": dqn_raw.get("apl", 0.0),
                "pcs": dqn_raw.get("pcs", 0),
                "mpta_deg": dqn_raw.get("mpta_deg", 0.0),
                "mdtc": dqn_raw.get("mdtc", 0.0),
                "runtime_sec": dqn_raw.get("runtime_sec", infer_t),
                "train_time_sec": ckpt.get("train_time_sec", 0.0),
                "episodes": ckpt.get("episodes", 0),
            }
        )

        env_astar = GridWorldEnv(**env_kwargs)
        t0 = time.perf_counter()
        path_astar = plan_astar(env_astar)
        t_astar = time.perf_counter() - t0
        baselines["astar"] = {"raw": kpis(path_astar, env_astar, runtime_sec=t_astar), "runtime_sec": t_astar}
        plot_path(env_astar, path_astar, out_root / f"{map_name}_astar_path.png")
        all_paths["astar"] = path_astar
        summary_rows.append(
            {
                "map": map_name,
                "method": "astar",
                "apl": baselines["astar"]["raw"].get("apl", 0.0),
                "pcs": baselines["astar"]["raw"].get("pcs", 0),
                "mpta_deg": baselines["astar"]["raw"].get("mpta_deg", 0.0),
                "mdtc": baselines["astar"]["raw"].get("mdtc", 0.0),
                "runtime_sec": baselines["astar"]["runtime_sec"],
                "train_time_sec": 0.0,
                "episodes": 0,
            }
        )

        env_rrt = GridWorldEnv(**env_kwargs)
        t0 = time.perf_counter()
        path_rrt = plan_rrt(env_rrt, iters=args.rrt_iters, step_size=1.5, goal_thresh=1.5)
        t_rrt = time.perf_counter() - t0
        baselines["rrt"] = {"raw": kpis(path_rrt, env_rrt, runtime_sec=t_rrt), "runtime_sec": t_rrt}
        plot_path(env_rrt, path_rrt, out_root / f"{map_name}_rrt_path.png")
        all_paths["rrt"] = path_rrt
        summary_rows.append(
            {
                "map": map_name,
                "method": "rrt",
                "apl": baselines["rrt"]["raw"].get("apl", 0.0),
                "pcs": baselines["rrt"]["raw"].get("pcs", 0),
                "mpta_deg": baselines["rrt"]["raw"].get("mpta_deg", 0.0),
                "mdtc": baselines["rrt"]["raw"].get("mdtc", 0.0),
                "runtime_sec": baselines["rrt"]["runtime_sec"],
                "train_time_sec": 0.0,
                "episodes": 0,
            }
        )

        metrics["baselines"] = baselines
        plot_all_paths(GridWorldEnv(**env_kwargs), all_paths, out_root / f"{map_name}_all_paths.png")

        if summary_rows:
            csv_path = out_root / "metrics_summary.csv"
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(
                    f,
                    fieldnames=[
                        "map",
                        "method",
                        "apl",
                        "pcs",
                        "mpta_deg",
                        "mdtc",
                        "runtime_sec",
                        "train_time_sec",
                        "episodes",
                    ],
                )
                writer.writeheader()
                writer.writerows(summary_rows)

    with open(out_root / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"Saved eval outputs to {out_root}")


if __name__ == "__main__":
    run()
