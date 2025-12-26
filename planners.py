import heapq
from typing import List, Tuple

import numpy as np

from iddqn_env import ACTION_DELTAS, GridWorldEnv


def plan_astar(env: GridWorldEnv) -> np.ndarray:
    start = tuple(env.start.tolist())
    goal = tuple(env.goal.tolist())
    obs = env.obstacle_map
    grid_size = env.grid_size
    moves = ACTION_DELTAS
    diag_cost = np.sqrt(2.0)

    def h(p):
        return np.hypot(p[0] - goal[0], p[1] - goal[1])

    open_set = []
    heapq.heappush(open_set, (h(start), 0.0, start, None))
    came_from = {}
    g_score = {start: 0.0}

    while open_set:
        _, g, current, parent = heapq.heappop(open_set)
        if current in came_from:
            continue
        came_from[current] = parent
        if current == goal:
            break
        for dx, dy in moves:
            nx, ny = current[0] + int(dx), current[1] + int(dy)
            if nx < 0 or ny < 0 or nx >= grid_size or ny >= grid_size:
                continue
            if obs[ny, nx]:
                continue
            step_cost = diag_cost if abs(dx) + abs(dy) == 2 else 1.0
            ng = g + step_cost
            npos = (nx, ny)
            if ng < g_score.get(npos, 1e9):
                g_score[npos] = ng
                heapq.heappush(open_set, (ng + h(npos), ng, npos, current))

    if goal not in came_from:
        return np.array([env.start], dtype=np.float32)

    path: List[Tuple[int, int]] = []
    cur = goal
    while cur is not None:
        path.append(cur)
        cur = came_from[cur]
    path.reverse()
    return np.array(path, dtype=np.float32)


def _line_free(p0: np.ndarray, p1: np.ndarray, obs: np.ndarray) -> bool:
    steps = int(np.ceil(np.linalg.norm(p1 - p0) * 2)) + 1
    for i in range(steps + 1):
        t = i / max(steps, 1)
        p = p0 * (1 - t) + p1 * t
        x, y = int(round(p[0])), int(round(p[1]))
        if x < 0 or y < 0 or y >= obs.shape[0] or x >= obs.shape[1]:
            return False
        if obs[y, x]:
            return False
    return True


def plan_rrt(env: GridWorldEnv, iters: int = 2000, step_size: float = 1.5, goal_thresh: float = 1.5) -> np.ndarray:
    obs = env.obstacle_map
    start = env.start.astype(np.float32)
    goal = env.goal.astype(np.float32)
    nodes = [start]
    parents = [-1]
    rng = np.random.default_rng(0)

    for _ in range(iters):
        if rng.random() < 0.2:
            sample = goal
        else:
            sample = rng.random(2) * (env.grid_size - 1)
        dists = np.linalg.norm(np.asarray(nodes) - sample, axis=1)
        idx = int(np.argmin(dists))
        direction = sample - nodes[idx]
        if np.linalg.norm(direction) < 1e-6:
            continue
        direction = direction / np.linalg.norm(direction)
        new_pt = nodes[idx] + direction * step_size
        if not _line_free(nodes[idx], new_pt, obs):
            continue
        nodes.append(new_pt)
        parents.append(idx)
        if np.linalg.norm(new_pt - goal) < goal_thresh:
            nodes.append(goal)
            parents.append(len(nodes) - 2)
            break

    if np.linalg.norm(nodes[-1] - goal) >= goal_thresh:
        return np.array([start], dtype=np.float32)

    path = []
    cur = len(nodes) - 1
    while cur >= 0:
        path.append(nodes[cur])
        cur = parents[cur]
    path.reverse()
    return np.array(path, dtype=np.float32)
