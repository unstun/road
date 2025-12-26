import argparse
import csv
import json
import math
import os
import time
from pathlib import Path
from typing import Dict

import numpy as np
import torch

from drl_runner import train_and_rollout
from iddqn_env import GridWorldEnv
from maps import make_preset_map
from metrics_plot import kpis, plot_all_paths, plot_path, plot_reward_curve
from planners import plan_astar, plan_rrt

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")


def run(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    output_root = Path("outputs")
    output_root.mkdir(exist_ok=True)
    run_dir = output_root / f"run_{int(time.time())}"
    run_dir.mkdir(parents=True, exist_ok=True)

    print(f"Saving results to {run_dir} (device={args.device}, episodes={args.episodes})")
    maps = ["fixed1", "fixed2", "fixed3", "fixed4"] if args.all_presets else [args.map]

    all_metrics: Dict[str, Dict] = {}
    summary_rows = []
    tag = f"_{args.save_tag}" if args.save_tag else ""

    for map_name in maps:
        obstacle_map, start, goal = make_preset_map(
            map_name,
            grid_size=args.grid_size,
            shape_scale=args.map_shape_scale,
            base_density=args.map_base_density,
            speckle_prob=args.map_speckle_prob,
        )

        def make_env():
            return GridWorldEnv(
                grid_size=args.grid_size,
                obstacle_map=obstacle_map,
                start=start,
                goal=goal,
                obstacle_density=args.obstacle_density,
                safe_radius=args.safe_radius,
                goal_radius=args.goal_radius,
                lambda_goal=args.lambda_goal,
                lambda_dist=args.lambda_dist,
                lambda_safe=args.lambda_safe,
                step_cost=args.step_cost,
                boundary_penalty=args.boundary_penalty,
                collision_penalty=args.collision_penalty,
                collision_terminate=args.collision_terminate,
            )

        env_dqn = make_env()
        res_dqn = train_and_rollout(
            env_dqn,
            episodes=args.episodes,
            max_steps=args.max_steps,
            batch_size=args.batch_size,
            replay_size=args.replay_size,
            agent_kwargs=dict(
                hidden=(128, 128, 128),
                lr=args.lr,
                gamma=args.gamma,
                epsilon_i=args.eps_init,
                epsilon_f=args.eps_final,
                epsilon_d=args.eps_decay,
                target_update=args.target_update,
                tau=args.tau,
                double=not args.no_double,
                device=args.device,
            ),
            log_every=args.log_every,
            label=f"{map_name}/dqn",
            stop_avg_reward=args.stop_avg_reward,
            stop_avg_window=args.stop_avg_window,
        )
        torch.save(
            {
                "agent_state_dict": res_dqn["agent_state_dict"],
                "agent_kwargs": res_dqn["agent_kwargs"],
                "map": map_name,
                "grid_size": args.grid_size,
                "episodes": res_dqn["episodes"],
            },
            run_dir / f"{map_name}_dqn{tag}.pth",
        )
        plot_path(env_dqn, res_dqn["path"], run_dir / f"{map_name}_dqn_path_raw.png")
        plot_path(env_dqn, res_dqn["path"], run_dir / f"{map_name}_dqn_path_smooth.png", smooth=res_dqn["path_smooth"])

        metrics_map = {"dqn": res_dqn["metrics"]}
        reward_curves = {"dqn": res_dqn["metrics"]["reward_curve"]}
        all_paths = {"dqn": res_dqn["path"]}

        if args.compare_baselines:
            env_astar = make_env()
            t0 = time.perf_counter()
            path_astar = plan_astar(env_astar)
            t_astar = time.perf_counter() - t0
            metrics_map["astar"] = {
                "raw": kpis(path_astar, env_astar, runtime_sec=t_astar),
                "runtime_sec": t_astar,
            }
            plot_path(env_astar, path_astar, run_dir / f"{map_name}_astar_path.png")
            all_paths["astar"] = path_astar

            env_rrt = make_env()
            t0 = time.perf_counter()
            path_rrt = plan_rrt(env_rrt, iters=args.rrt_iters, step_size=1.5, goal_thresh=1.5)
            t_rrt = time.perf_counter() - t0
            metrics_map["rrt"] = {
                "raw": kpis(path_rrt, env_rrt, runtime_sec=t_rrt),
                "runtime_sec": t_rrt,
            }
            plot_path(env_rrt, path_rrt, run_dir / f"{map_name}_rrt_path.png")
            all_paths["rrt"] = path_rrt

        all_metrics[map_name] = metrics_map
        if args.compare_baselines:
            plot_all_paths(env_dqn, all_paths, run_dir / f"{map_name}_all_paths.png")
            plot_reward_curve(reward_curves, run_dir / f"{map_name}_reward_curve.png")

        # flatten summary rows
        for method, m in metrics_map.items():
            raw = m.get("raw", {})
            summary_rows.append(
                {
                    "map": map_name,
                    "method": method,
                    "apl": raw.get("apl", 0.0),
                    "pcs": raw.get("pcs", 0),
                    "mpta_deg": raw.get("mpta_deg", 0.0),
                    "mdtc": raw.get("mdtc", 0.0),
                    "runtime_sec": raw.get("runtime_sec", m.get("runtime_sec", 0.0)),
                    "train_time_sec": m.get("train_time_sec", 0.0),
                    "episodes": m.get("episodes", 0),
                }
            )

    with open(run_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(all_metrics, f, indent=2)

    # write CSV summary
    if summary_rows:
        csv_path = run_dir / "metrics_summary.csv"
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

    print(f"Saved results to {run_dir}")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=1200)
    p.add_argument("--max-steps", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--replay-size", type=int, default=10_000)
    p.add_argument("--lr", type=float, default=0.0025)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--target-update", type=int, default=4, help="Hard target sync interval (used when tau<=0)")
    p.add_argument("--tau", type=float, default=0.01, help="Soft target update coeff; set 0 to revert to hard updates")
    p.add_argument("--eps-init", type=float, default=0.9)
    p.add_argument("--eps-final", type=float, default=0.01)
    p.add_argument("--eps-decay", type=float, default=300.0)
    p.add_argument("--safe-radius", type=float, default=0.6)
    p.add_argument("--goal-radius", type=float, default=math.sqrt(2) / 2.0)
    p.add_argument("--lambda-goal", type=float, default=10.0, help="λ1: target reward (positive)")
    p.add_argument("--lambda-dist", type=float, default=-0.35, help="λ2: distance reward (negative constant)")
    p.add_argument("--lambda-safe", type=float, default=-1.0, help="λ4: obstacle reward when OD < Rs (negative)")
    p.add_argument("--boundary-penalty", type=float, default=-10.0, help="λ3: boundary penalty (negative)")
    p.add_argument("--collision-penalty", type=float, default=0.0, help="Optional collision penalty (not in paper)")
    p.add_argument("--collision-terminate", action="store_true", help="Terminate episode on collision (not in paper)")
    p.add_argument("--step-cost", type=float, default=0.0, help="Per-step shaping (not in paper)")
    p.add_argument("--grid-size", type=int, default=60)
    p.add_argument("--obstacle-density", type=float, default=0.18)
    p.add_argument("--map", type=str, default="fixed1")
    p.add_argument("--map-shape-scale", type=int, default=None, help="Override tetromino block scale (smaller=thinner obstacles)")
    p.add_argument("--map-base-density", type=float, default=None, help="Override target obstacle coverage (lower = sparser)")
    p.add_argument("--map-speckle-prob", type=float, default=None, help="Probability for tiny speckle noise (set 0 to remove)")
    p.add_argument("--all-presets", action="store_true")
    p.add_argument("--no-double", action="store_true")
    p.add_argument("--compare-baselines", action="store_true")
    # Backward compatibility; not used now that only one DQN is trained, but accepted to avoid CLI errors.
    p.add_argument("--baseline-episodes", type=int, default=1200)
    p.add_argument("--rrt-iters", type=int, default=2000)
    p.add_argument("--stop-avg-reward", type=float, default=None, help="Early stop if last N episodes avg reward >= value")
    p.add_argument("--stop-avg-window", type=int, default=50, help="Window size for early-stop average reward check")
    p.add_argument("--save-tag", type=str, default=None, help="Append a custom tag to saved checkpoint names")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--log-every", type=int, default=200, help="Print training progress every N episodes (0 to disable)")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(args)
