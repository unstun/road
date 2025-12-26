import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np

# 8-connected motion (grid step = 1.0 m)
ACTION_DELTAS = np.array(
    [
        (0, 1),    # up
        (0, -1),   # down
        (1, 0),    # right
        (-1, 0),   # left
        (1, 1),    # up-right
        (1, -1),   # down-right
        (-1, 1),   # up-left
        (-1, -1),  # down-left
    ],
    dtype=np.int64,
)


@dataclass
class StepResult:
    state: np.ndarray
    reward: float
    done: bool
    info: Dict


class GridWorldEnv:
    """
    Grid world (default 30x30) with 8-connected moves.
    State follows the paper: [x, y, TD, OD, sensor_scan...], where TD is the
    Euclidean distance to the goal, OD is the minimum obstacle distance within
    the sensor range, and sensor_scan provides 8 ray distances.
    """

    def __init__(
        self,
        grid_size: int = 30,
        obstacle_map: Optional[np.ndarray] = None,
        obstacle_density: float = 0.18,
        seed: int = 0,
        start: Tuple[int, int] = (0, 0),
        goal: Tuple[int, int] = (29, 29),
        safe_radius: float = 0.6,
        goal_radius: float = math.sqrt(2) / 2.0,
        boundary_penalty: float = -10.0,   # λ3
        collision_penalty: float = 0.0,
        collision_terminate: bool = False,
        lambda_goal: float = 10.0,         # λ1
        lambda_dist: float = -0.35,        # λ2 (negative constant)
        lambda_safe: float = -1.0,         # λ4 (negative constant)
        step_cost: float = 0.0,            # optional shaping (not in paper)
    ):
        self.grid_size = grid_size
        self.rng = np.random.default_rng(seed)
        # Full-map observability: use large range for metrics; distances are global.
        self.sensor_range = math.sqrt(2) * grid_size
        self.safe_radius = safe_radius
        self.goal_radius = goal_radius
        self.boundary_penalty = boundary_penalty
        self.collision_penalty = collision_penalty
        self.collision_terminate = collision_terminate
        self.lambda_goal = lambda_goal
        self.lambda_dist = lambda_dist
        self.lambda_safe = lambda_safe
        self.step_cost = step_cost
        self.start = np.array(start, dtype=np.int64)
        self.goal = np.array(goal, dtype=np.int64)

        if obstacle_map is None:
            self.obstacle_map = self._random_obstacles(obstacle_density)
        else:
            assert obstacle_map.shape == (grid_size, grid_size)
            self.obstacle_map = obstacle_map.astype(bool)

        self.pos = self.start.copy()
        self.path = [self.pos.copy()]

    def _random_obstacles(self, density: float) -> np.ndarray:
        grid = self.rng.random((self.grid_size, self.grid_size)) < density
        grid[self.start[1], self.start[0]] = False
        grid[self.goal[1], self.goal[0]] = False
        return grid

    def reset(self) -> np.ndarray:
        self.pos = self.start.copy()
        self.path = [self.pos.copy()]
        return self._get_state()

    def step(self, action_idx: int) -> StepResult:
        delta = ACTION_DELTAS[action_idx]
        next_pos = self.pos + delta
        reward_components = {}
        done = False

        # r3: boundary reward (eq. 12)
        out_of_bounds = np.logical_or(next_pos < 0, next_pos >= self.grid_size).any()
        if out_of_bounds:
            reward_components["boundary"] = self.boundary_penalty
            next_pos = np.clip(next_pos, 0, self.grid_size - 1)

        # Obstacle occupancy: stay in place; optionally penalize/terminate.
        collided = self.obstacle_map[next_pos[1], next_pos[0]]
        if collided:
            if self.collision_penalty != 0.0:
                reward_components["collision"] = self.collision_penalty
            if self.collision_terminate:
                done = True
        else:
            self.pos = next_pos

        # Always record the attempted pose.
        self.path.append(self.pos.copy())

        dist_goal = float(np.linalg.norm(self.goal - self.pos))
        min_sensor = self._min_obstacle_distance(self.pos)

        # r1: target reward (eq. 10)
        if dist_goal <= self.goal_radius:
            reward_components["goal"] = self.lambda_goal
            done = True

        # r2: distance heuristic (eq. 11) -- λ2 is negative
        reward_components["distance"] = self.lambda_dist * dist_goal

        # r4: obstacle reward (eq. 13)
        if min_sensor < self.safe_radius:
            reward_components["obstacle"] = self.lambda_safe

        # Optional per-step shaping (not in the paper)
        if self.step_cost != 0.0:
            reward_components["step"] = self.step_cost

        reward = float(sum(reward_components.values()))

        state = self._get_state()
        info = {
            "pos": self.pos.copy(),
            "dist_goal": dist_goal,
            "min_sensor": min_sensor,
            "components": reward_components,
        }
        return StepResult(state=state, reward=reward, done=done, info=info)

    # State: [x, y, TD, OD, sensor_scan...]
    def _get_state(self) -> np.ndarray:
        x, y = self.pos.astype(np.float32)
        td = float(np.linalg.norm(self.goal - self.pos))
        od = self._min_obstacle_distance(self.pos)
        scan = self._sensor_scan()
        return np.asarray([x, y, td, od, *scan], dtype=np.float32)

    def _min_obstacle_distance(self, pos: np.ndarray) -> float:
        """
        Global minimum obstacle distance (omniscient setting).
        """
        oy, ox = np.nonzero(self.obstacle_map)
        if len(ox) == 0:
            return float(self.sensor_range)
        pts = np.stack([ox, oy], axis=1)
        diff = pts - pos
        dists = np.linalg.norm(diff, axis=1)
        return float(dists.min())

    def _sensor_scan(self) -> np.ndarray:
        """
        8-direction ray distances (aligned with ACTION_DELTAS).
        Rays stop at first obstacle or boundary (no sensor range limit).
        """
        scan = []
        step = 0.25
        for delta in ACTION_DELTAS:
            direction = delta.astype(np.float32)
            norm = np.linalg.norm(direction)
            if norm < 1e-6:
                scan.append(self.sensor_range)
                continue
            direction = direction / norm
            dist = 0.0
            while dist < self.sensor_range:
                dist += step
                probe = self.pos.astype(np.float32) + direction * dist
                px, py = float(probe[0]), float(probe[1])
                if px < 0 or py < 0 or px >= self.grid_size or py >= self.grid_size:
                    break
                ix, iy = int(round(px)), int(round(py))
                ix = min(max(ix, 0), self.grid_size - 1)
                iy = min(max(iy, 0), self.grid_size - 1)
                if self.obstacle_map[iy, ix]:
                    break
            scan.append(dist)
        return np.asarray(scan, dtype=np.float32)
