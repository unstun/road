import argparse
from pathlib import Path
from typing import Tuple

import matplotlib.pyplot as plt
import numpy as np

from maps import make_preset_map


def render_ascii(grid: np.ndarray, start: Tuple[int, int], goal: Tuple[int, int]) -> None:
    h, w = grid.shape
    print(f"Grid {w}x{h}, obstacles={int(grid.sum())}")
    for y in range(h - 1, -1, -1):
        row = []
        for x in range(w):
            if (x, y) == start:
                row.append("S ")
            elif (x, y) == goal:
                row.append("G ")
            elif grid[y, x]:
                row.append("##")
            else:
                row.append("..")
        print("".join(row))


def save_png(grid: np.ndarray, start: Tuple[int, int], goal: Tuple[int, int], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(grid, cmap="Greys", origin="lower")
    ax.scatter(start[0], start[1], c="green", marker="o", s=80, label="start")
    ax.scatter(goal[0], goal[1], c="blue", marker="*", s=120, label="goal")
    ax.set_xlim(-1, grid.shape[1])
    ax.set_ylim(-1, grid.shape[0])
    ax.set_title(out_path.stem)
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--map", type=str, default="fixed1", help="fixed1..fixed4 or random")
    p.add_argument("--grid-size", type=int, default=60)
    p.add_argument("--shape-scale", type=int, default=None)
    p.add_argument("--base-density", type=float, default=None)
    p.add_argument("--speckle-prob", type=float, default=None)
    p.add_argument("--seed", type=int, default=None, help="Only used when --map random")
    p.add_argument("--uniform-tile", type=int, default=None, help="Uniform fill tile size (smaller = denser)")
    p.add_argument("--uniform-gap", type=int, default=None, help="Min gap (cells) around uniform obstacles")
    p.add_argument("--barrier-count", type=int, default=None, help="Number of barrier walls (diverse maps)")
    p.add_argument("--ascii", action="store_true", help="Print ASCII map to console")
    p.add_argument("--out", type=str, default=None, help="Save PNG path (optional)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    map_name = args.map
    if args.seed is not None and map_name == "random":
        map_name = f"random{args.seed}"

    grid, start, goal = make_preset_map(
        map_name,
        grid_size=args.grid_size,
        shape_scale=args.shape_scale,
        base_density=args.base_density,
        speckle_prob=args.speckle_prob,
        uniform_tile=args.uniform_tile,
        uniform_gap=args.uniform_gap,
        barrier_count=args.barrier_count,
    )

    do_ascii = args.ascii or args.out is None
    if do_ascii:
        render_ascii(grid, start, goal)

    if args.out:
        out_path = Path(args.out)
        save_png(grid, start, goal, out_path)
        print(f"Saved PNG to {out_path}")


if __name__ == "__main__":
    main()
