from __future__ import annotations
from typing import Dict, List, Optional, Tuple
import heapq
import numpy as np


# Base tetromino footprints (y, x) offsets
_TETROMINO_BASE: List[List[Tuple[int, int]]] = [
    [(0, 0), (0, 1), (0, 2), (0, 3)],  # I
    [(0, 0), (0, 1), (1, 0), (1, 1)],  # O
    [(0, 0), (0, 1), (0, 2), (1, 1)],  # T
    [(0, 0), (1, 0), (2, 0), (2, 1)],  # L
    [(0, 1), (1, 1), (2, 1), (2, 0)],  # J
    [(0, 0), (0, 1), (1, 1), (1, 2)],  # S
    [(0, 1), (0, 2), (1, 0), (1, 1)],  # Z
]


def _normalize(coords: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """Shift coordinates to the top-left corner and sort."""
    if not coords:
        return []
    min_y = min(y for y, _ in coords)
    min_x = min(x for _, x in coords)
    out = [(y - min_y, x - min_x) for y, x in coords]
    out.sort()
    return out


def _rotate90(coords: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """Rotate 90 degrees and normalize."""
    rot = [(x, -y) for y, x in coords]
    return _normalize(rot)


def _inflate_shape(coords: List[Tuple[int, int]], scale: int) -> List[Tuple[int, int]]:
    """Expand each 1x1 cell to a scale x scale block."""
    if scale <= 1:
        return _normalize(coords)
    inflated = []
    for y, x in coords:
        for dy in range(scale):
            for dx in range(scale):
                inflated.append((y * scale + dy, x * scale + dx))
    return _normalize(inflated)


def _generate_variants(scale: int) -> List[List[Tuple[int, int]]]:
    """Generate all unique rotations for scaled tetromino shapes."""
    seen = set()
    variants = []
    for base_shape in _TETROMINO_BASE:
        cur = _normalize(_inflate_shape(base_shape, scale))
        for _ in range(4):
            key = tuple(cur)
            if key not in seen:
                seen.add(key)
                variants.append(cur)
            cur = _rotate90(cur)
    return variants


def _clear_radius(grid: np.ndarray, center: Tuple[int, int], radius: int) -> None:
    """Clear a square patch around a point."""
    cx, cy = center
    y0 = max(0, cy - radius)
    y1 = min(grid.shape[0], cy + radius + 1)
    x0 = max(0, cx - radius)
    x1 = min(grid.shape[1], cx + radius + 1)
    grid[y0:y1, x0:x1] = False


def _has_neighbor(grid: np.ndarray, x: int, y: int, gap: int) -> bool:
    if gap <= 0:
        return False
    h, w = grid.shape
    y0 = max(0, y - gap)
    y1 = min(h, y + gap + 1)
    x0 = max(0, x - gap)
    x1 = min(w, x + gap + 1)
    return bool(grid[y0:y1, x0:x1].any())


def _uniform_fill(
    grid: np.ndarray,
    forbidden: np.ndarray,
    target_density: float,
    rng: np.random.Generator,
    tile_size: int = 3,
    min_gap: int = 1,
) -> None:
    """Add extra single-cell obstacles in a roughly uniform way."""
    if target_density <= 0.0:
        return
    h, w = grid.shape
    target = int(target_density * h * w)
    count = int(grid.sum())
    if count >= target:
        return

    tile_size = max(1, int(tile_size))
    for tile in range(tile_size, 0, -1):
        tiles = []
        for y0 in range(0, h, tile):
            for x0 in range(0, w, tile):
                cells = []
                y1 = min(h, y0 + tile)
                x1 = min(w, x0 + tile)
                for y in range(y0, y1):
                    for x in range(x0, x1):
                        if grid[y, x] or forbidden[y, x]:
                            continue
                        cells.append((x, y))
                if cells:
                    tiles.append(cells)
        rng.shuffle(tiles)
        for cells in tiles:
            if count >= target:
                return
            rng.shuffle(cells)
            placed = False
            for x, y in cells:
                if min_gap > 0 and _has_neighbor(grid, x, y, min_gap):
                    continue
                grid[y, x] = True
                count += 1
                placed = True
                break
            if not placed:
                continue


def make_big_tetromino_map(
    grid_size: int = 40,
    seed: Optional[int] = 42,
    shape_scale: int = 3,
    base_density: float = 0.38,
    clearance: int = 3,
    shape_gap: int = 4,
    uniform_fill: bool = True,
    uniform_tile: int = 4,
    uniform_gap: int = 6,
) -> Tuple[np.ndarray, Tuple[int, int], Tuple[int, int]]:
    """Generate a dense map composed of enlarged tetromino blocks."""
    rng = np.random.default_rng(seed)
    grid = np.zeros((grid_size, grid_size), dtype=bool)

    start = (1, 1)
    goal = (grid_size - 2, grid_size - 2)

    shape_variants = _generate_variants(shape_scale)

    avg_block_area = 4 * (shape_scale * shape_scale)
    target_obstacle_area = (grid_size * grid_size) * base_density
    n_shapes = max(1, int(target_obstacle_area / avg_block_area))
    print(
        f"Map {grid_size}x{grid_size}: scale={shape_scale}, "
        f"density~{base_density:.2f}, planned blocks={n_shapes}"
    )

    forbidden = np.zeros_like(grid, dtype=bool)

    def _mark_clear_zone(center_xy: Tuple[int, int]) -> None:
        cx, cy = center_xy
        safe_r = clearance + shape_scale // 2
        y0 = max(0, cy - safe_r)
        y1 = min(grid_size, cy + safe_r + 1)
        x0 = max(0, cx - safe_r)
        x1 = min(grid_size, cx + safe_r + 1)
        forbidden[y0:y1, x0:x1] = True

    _mark_clear_zone(start)
    _mark_clear_zone(goal)

    # Stratified sampling to keep shapes spread out.
    cell_n = int(np.ceil(np.sqrt(n_shapes * 1.1)))
    cell_n = max(2, min(cell_n, max(2, grid_size // max(shape_scale, 1))))
    y_edges = np.linspace(0, grid_size, cell_n + 1)
    x_edges = np.linspace(0, grid_size, cell_n + 1)
    cells = []
    for cy in range(cell_n):
        for cx in range(cell_n):
            cells.append(
                (
                    int(y_edges[cy]),
                    int(y_edges[cy + 1]),
                    int(x_edges[cx]),
                    int(x_edges[cx + 1]),
                )
            )
    rng.shuffle(cells)

    def _place_shape(footprint: List[Tuple[int, int]], cell_rect: Tuple[int, int, int, int]) -> bool:
        y0, y1, x0, x1 = cell_rect
        shape_h = max(y for y, _ in footprint) + 1
        shape_w = max(x for _, x in footprint) + 1

        search_y0 = max(0, y0 - shape_h // 2)
        search_y1 = min(grid_size - shape_h, y1)
        search_x0 = max(0, x0 - shape_w // 2)
        search_x1 = min(grid_size - shape_w, x1)
        if search_y1 < search_y0 or search_x1 < search_x0:
            return False

        for _ in range(50):
            oy = rng.integers(search_y0, search_y1 + 1)
            ox = rng.integers(search_x0, search_x1 + 1)
            coords = [(oy + y, ox + x) for y, x in footprint]

            collision = False
            for cy, cx in coords:
                if grid[cy, cx] or forbidden[cy, cx]:
                    collision = True
                    break
                if shape_gap > 0 and _has_neighbor(grid, cx, cy, shape_gap):
                    collision = True
                    break

            if not collision:
                for cy, cx in coords:
                    grid[cy, cx] = True
                return True
        return False

    cell_idx = 0
    placed_count = 0
    for _ in range(n_shapes):
        shape = shape_variants[rng.integers(0, len(shape_variants))]
        start_cell_idx = cell_idx
        for offset in range(len(cells)):
            curr_cell = cells[(start_cell_idx + offset) % len(cells)]
            if _place_shape(shape, curr_cell):
                placed_count += 1
                cell_idx = (start_cell_idx + offset + 1) % len(cells)
                break

    if uniform_fill:
        _uniform_fill(
            grid,
            forbidden,
            base_density,
            rng,
            tile_size=uniform_tile,
            min_gap=uniform_gap,
        )

    print(f"Placed {placed_count}/{n_shapes} blocks")

    grid[start[1], start[0]] = False
    grid[goal[1], goal[0]] = False
    return grid, start, goal


def _bfs_reachable(grid: np.ndarray, start: Tuple[int, int], goal: Tuple[int, int]) -> bool:
    H, W = grid.shape
    sx, sy = start
    gx, gy = goal
    if grid[sy, sx] or grid[gy, gx]:
        return False
    q = [(sx, sy)]
    vis = np.zeros_like(grid, dtype=bool)
    vis[sy, sx] = True
    for x, y in q:
        if (x, y) == (gx, gy):
            return True
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nx, ny = x + dx, y + dy
            if 0 <= nx < W and 0 <= ny < H and (not grid[ny, nx]) and (not vis[ny, nx]):
                vis[ny, nx] = True
                q.append((nx, ny))
    return False


def _astar_path(
    grid: np.ndarray,
    start: Tuple[int, int],
    goal: Tuple[int, int],
    penalty: Optional[np.ndarray] = None,
) -> Optional[List[Tuple[int, int]]]:
    """4-neighbor A* on boolean obstacle grid; penalty adds extra cell cost."""
    H, W = grid.shape
    sx, sy = start
    gx, gy = goal
    if grid[sy, sx] or grid[gy, gx]:
        return None

    def h(x: int, y: int) -> int:
        return abs(x - gx) + abs(y - gy)

    INF = 10**18
    gscore = np.full((H, W), INF, dtype=np.int64)
    gscore[sy, sx] = 0

    parent: Dict[Tuple[int, int], Tuple[int, int]] = {}
    pq = []
    heapq.heappush(pq, (h(sx, sy), 0, sx, sy))

    while pq:
        f, g, x, y = heapq.heappop(pq)
        if (x, y) == (gx, gy):
            # reconstruct
            path = [(x, y)]
            while (x, y) != (sx, sy):
                x, y = parent[(x, y)]
                path.append((x, y))
            path.reverse()
            return path

        if g != gscore[y, x]:
            continue

        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nx, ny = x + dx, y + dy
            if not (0 <= nx < W and 0 <= ny < H):
                continue
            if grid[ny, nx]:
                continue

            step = 1
            if penalty is not None:
                step += int(penalty[ny, nx])

            ng = g + step
            if ng < gscore[ny, nx]:
                gscore[ny, nx] = ng
                parent[(nx, ny)] = (x, y)
                heapq.heappush(pq, (ng + h(nx, ny), ng, nx, ny))

    return None


def _path_overlap_ratio(p1: List[Tuple[int, int]], p2: List[Tuple[int, int]]) -> float:
    s1, s2 = set(p1), set(p2)
    inter = len(s1 & s2)
    denom = max(1, min(len(s1), len(s2)))
    return inter / denom


def _add_barriers_with_gates(
    grid: np.ndarray,
    rng: np.random.Generator,
    forbidden: np.ndarray,
    barrier_count: int = 3,
    thickness: int = 2,
    gates_per_barrier: int = 2,
    gate_width: int = 4,
    allow_horizontal: bool = False,
    barrier_span_ratio: float = 0.4,
) -> None:
    """Add walls (obstacles) with multiple gates (openings)."""
    H, W = grid.shape
    span_ratio = min(1.0, max(0.05, barrier_span_ratio))

    for _ in range(barrier_count):
        vertical = True if not allow_horizontal else (rng.random() < 0.5)
        if vertical:
            span = max(6, int(H * span_ratio))
            y_start = int(rng.integers(1, max(2, H - span)))
            y_end = min(H - 1, y_start + span)
            x = int(rng.integers(2, W - 2))
            x0 = max(0, x - thickness // 2)
            x1 = min(W, x0 + thickness)
            # draw wall
            for yy in range(y_start, y_end):
                if not forbidden[yy, x0:x1].any():
                    grid[yy, x0:x1] = True
            # carve gates
            for _g in range(gates_per_barrier):
                if y_end - y_start <= gate_width + 2:
                    break
                gy = int(rng.integers(y_start, y_end - gate_width))
                grid[gy : gy + gate_width, x0:x1] = False
        else:
            span = max(6, int(W * span_ratio))
            x_start = int(rng.integers(1, max(2, W - span)))
            x_end = min(W - 1, x_start + span)
            y = int(rng.integers(2, H - 2))
            y0 = max(0, y - thickness // 2)
            y1 = min(H, y0 + thickness)
            for xx in range(x_start, x_end):
                if not forbidden[y0:y1, xx].any():
                    grid[y0:y1, xx] = True
            for _g in range(gates_per_barrier):
                if x_end - x_start <= gate_width + 2:
                    break
                gx = int(rng.integers(x_start, x_end - gate_width))
                grid[y0:y1, gx : gx + gate_width] = False


def make_big_tetromino_map_diverse(
    grid_size: int = 40,
    seed: Optional[int] = 42,
    shape_scale: int = 3,
    base_density: float = 0.38,
    clearance: int = 3,
    shape_gap: int = 4,
    barrier_count: int = 0,
    barrier_thickness: Optional[int] = None,
    gates_per_barrier: int = 2,
    gate_width: Optional[int] = None,
    allow_horizontal_barriers: bool = False,
    barrier_span_ratio: float = 0.4,
    diversity_overlap_max: float = 0.80,
    diversity_attempts: int = 60,
    uniform_fill: bool = True,
    uniform_tile: int = 4,
    uniform_gap: int = 6,
) -> Tuple[np.ndarray, Tuple[int, int], Tuple[int, int]]:
    """
    在你原思路上增加：
    1) barrier walls + gates，制造全局决策点
    2) 用 A* + “惩罚重跑”筛选，确保存在至少两条明显不同的路径
    """
    if barrier_thickness is None:
        barrier_thickness = max(2, shape_scale)
    if gate_width is None:
        gate_width = max(3, shape_scale + 1)

    # 这里假设你已经有：_generate_variants、_clear_radius、make_big_tetromino_map 的核心放置逻辑
    # 为了不大改你的结构，这里用“重试生成”包一层：每次生成后加barrier并筛选多路径差异
    from copy import deepcopy

    # 你原来的函数：make_big_tetromino_map(grid_size, seed, shape_scale, base_density, clearance)
    # 直接复用它生成“初稿”，然后再叠加barrier与筛选
    from typing import Callable

    def _one(seed_i: Optional[int]) -> Tuple[np.ndarray, Tuple[int, int], Tuple[int, int]]:
        grid, start, goal = make_big_tetromino_map(
            grid_size=grid_size,
            seed=seed_i,
            shape_scale=shape_scale,
            base_density=base_density,
            clearance=clearance,
            shape_gap=shape_gap,
            uniform_fill=uniform_fill,
            uniform_tile=uniform_tile,
            uniform_gap=uniform_gap,
        )
        # forbidden 这里用你原逻辑：start/goal 周围禁放区
        forbidden = np.zeros_like(grid, dtype=bool)

        def _mark(center_xy: Tuple[int, int]) -> None:
            cx, cy = center_xy
            safe_r = clearance + shape_scale // 2
            y0 = max(0, cy - safe_r)
            y1 = min(grid_size, cy + safe_r + 1)
            x0 = max(0, cx - safe_r)
            x1 = min(grid_size, cx + safe_r + 1)
            forbidden[y0:y1, x0:x1] = True

        _mark(start)
        _mark(goal)

        rng = np.random.default_rng(seed_i)
        _add_barriers_with_gates(
            grid=grid,
            rng=rng,
            forbidden=forbidden,
            barrier_count=barrier_count,
            thickness=barrier_thickness,
            gates_per_barrier=gates_per_barrier,
            gate_width=gate_width,
            allow_horizontal=allow_horizontal_barriers,
            barrier_span_ratio=barrier_span_ratio,
        )
        _clear_radius(grid, start, clearance + shape_scale // 2)
        _clear_radius(grid, goal, clearance + shape_scale // 2)
        return grid, start, goal

    base_seed = seed if seed is not None else int(np.random.randint(0, 10**9))
    best = None

    for k in range(diversity_attempts):
        grid, start, goal = _one(base_seed + k)

        # 必须可达
        if not _bfs_reachable(grid, start, goal):
            continue

        p1 = _astar_path(grid, start, goal)
        if not p1:
            continue

        # 惩罚 p1 上的格子，再跑一次 A*，逼出另一条通路（如果存在）
        penalty = np.zeros_like(grid, dtype=np.int32)
        for (x, y) in p1:
            penalty[y, x] = 10  # 惩罚强度可调：越大越倾向绕开原路径

        p2 = _astar_path(grid, start, goal, penalty=penalty)
        if not p2:
            continue

        overlap = _path_overlap_ratio(p1, p2)
        if overlap <= diversity_overlap_max:
            return grid, start, goal

        # 记录一个“最不重合”的备选，避免全失败时直接丢最后一次
        if best is None or overlap < best[0]:
            best = (overlap, grid, start, goal)

    # 如果筛选失败，返回最不重合的那个（或最后一次）
    if best is not None:
        _, grid, start, goal = best
        return grid, start, goal

    # 兜底：至少返回一次生成结果
    grid, start, goal = _one(base_seed)
    return grid, start, goal


def make_preset_map(
    map_name: str,
    grid_size: int = 60,
    shape_scale: Optional[int] = None,
    shape_gap: Optional[int] = None,
    base_density: Optional[float] = None,
    speckle_prob: Optional[float] = None,
    uniform_tile: Optional[int] = None,
    uniform_gap: Optional[int] = None,
    barrier_count: Optional[int] = None,
    barrier_thickness: Optional[int] = None,
    gates_per_barrier: Optional[int] = None,
    gate_width: Optional[int] = None,
    barrier_span_ratio: Optional[float] = None,
    allow_horizontal_barriers: Optional[bool] = None,
    diversity_overlap_max: Optional[float] = None,
    diversity_attempts: Optional[int] = None,
) -> Tuple[np.ndarray, Tuple[int, int], Tuple[int, int]]:
    """
    Return (obstacle_map, start, goal) for preset layouts.

    Supported names:
    - fixed1..fixed4: deterministic layouts.
    - random or random<seed>: random layout with diverse-path filtering.
    Optional overrides:
    - shape_scale: resize tetromino blocks (smaller number = smaller blocks).
    - shape_gap: minimum empty padding around each tetromino block.
    - base_density: tweak target obstacle coverage.
    - speckle_prob: add/remove tiny speckle noise (set 0 to disable).
    - barrier_span_ratio: fraction of map height/width used for each barrier length (smaller -> shorter walls).
    - allow_horizontal_barriers: enable horizontal barrier walls (default uses vertical only).
    - diversity_overlap_max: maximum allowed overlap ratio between two A* paths (smaller -> more distinct maps).
    - diversity_attempts: number of regeneration attempts to find a distinct-map instance.
    """
    name = map_name.lower()

    if name.startswith("random"):
        suffix = name[len("random") :]
        seed: Optional[int]
        if suffix:
            try:
                seed = int(suffix)
            except ValueError:
                seed = None
        else:
            seed = None

        shape_scale_val = shape_scale if shape_scale is not None else (2 if grid_size <= 60 else 3)
        shape_gap_val = shape_gap if shape_gap is not None else 4
        base_density_val = base_density if base_density is not None else (0.36 if grid_size >= 36 else 0.32)
        clearance = max(3, shape_scale_val)
        allow_horizontal_barriers_val = allow_horizontal_barriers if allow_horizontal_barriers is not None else False
        barrier_span_ratio_val = barrier_span_ratio if barrier_span_ratio is not None else 0.4
        # Defaults tuned to create decision points (barriers + gates) so different planners produce distinct paths.
        # Pass barrier_count=0 to disable barriers and recover the prior behavior.
        barrier_count_val = barrier_count if barrier_count is not None else (3 if grid_size >= 40 else 2)
        barrier_thickness_val = barrier_thickness if barrier_thickness is not None else max(3, shape_scale_val + 1)
        gates_per_barrier_val = gates_per_barrier if gates_per_barrier is not None else 2
        gate_width_val = gate_width if gate_width is not None else max(6, shape_scale_val + 4)

        diversity_overlap_max_val = diversity_overlap_max if diversity_overlap_max is not None else 0.60
        diversity_attempts_val = diversity_attempts if diversity_attempts is not None else 120

        kwargs = dict(
            grid_size=grid_size,
            seed=seed,
            shape_scale=shape_scale_val,
            shape_gap=shape_gap_val,
            base_density=base_density_val,
            clearance=clearance,
            allow_horizontal_barriers=allow_horizontal_barriers_val,
            barrier_count=barrier_count_val,
            barrier_thickness=barrier_thickness_val,
            gates_per_barrier=gates_per_barrier_val,
            gate_width=gate_width_val,
            barrier_span_ratio=barrier_span_ratio_val,
            diversity_overlap_max=diversity_overlap_max_val,
            diversity_attempts=diversity_attempts_val,
        )
        if uniform_tile is not None:
            kwargs["uniform_tile"] = uniform_tile
        if uniform_gap is not None:
            kwargs["uniform_gap"] = uniform_gap
        if barrier_count is not None:
            kwargs["barrier_count"] = barrier_count
        if barrier_thickness is not None:
            kwargs["barrier_thickness"] = barrier_thickness
        if gates_per_barrier is not None:
            kwargs["gates_per_barrier"] = gates_per_barrier
        if gate_width is not None:
            kwargs["gate_width"] = gate_width

        grid, start, goal = make_big_tetromino_map_diverse(**kwargs)

        rng = np.random.default_rng(seed)
        sp = speckle_prob if speckle_prob is not None else 0.0
        if sp > 0.0:
            speckle = rng.random(grid.shape) < sp
            grid = np.logical_or(grid, speckle)
        _clear_radius(grid, start, clearance + shape_scale_val // 2)
        _clear_radius(grid, goal, clearance + shape_scale_val // 2)
        return grid, start, goal

    preset_cfg = {
    # Fixed maps: add global barriers with gates to create clear decision points
    # so different planning methods (A*, RRT, RL) produce visibly different routes.
    "fixed1": dict(
        seed=0,
        shape_scale=2,
        base_density=0.36,
        clearance=3,
        barrier_count=3,
        barrier_thickness=3,
        gates_per_barrier=2,
        gate_width=6,
        diversity_overlap_max=0.55,
        diversity_attempts=150,
    ),
    "fixed2": dict(
        seed=1,
        shape_scale=2,
        base_density=0.38,
        clearance=3,
        barrier_count=3,
        barrier_thickness=3,
        gates_per_barrier=2,
        gate_width=6,
        diversity_overlap_max=0.55,
        diversity_attempts=150,
    ),
    "fixed3": dict(
        seed=2,
        shape_scale=3,
        base_density=0.40,
        clearance=3,
        barrier_count=4,
        barrier_thickness=4,
        gates_per_barrier=2,
        gate_width=7,
        diversity_overlap_max=0.55,
        diversity_attempts=180,
    ),
    "fixed4": dict(
        seed=3,
        shape_scale=3,
        base_density=0.37,
        clearance=4,
        barrier_count=4,
        barrier_thickness=4,
        gates_per_barrier=2,
        gate_width=7,
        diversity_overlap_max=0.55,
        diversity_attempts=180,
    ),
    }

    if name not in preset_cfg:
        raise ValueError(f"Unknown map '{map_name}'. Use fixed1..fixed4 or random<seed>.")

    cfg = preset_cfg[name].copy()
    if shape_scale is not None:
        cfg["shape_scale"] = shape_scale
    if base_density is not None:
        cfg["base_density"] = base_density
    if cfg["clearance"] < cfg["shape_scale"]:
        cfg["clearance"] = cfg["shape_scale"]

    kwargs = dict(grid_size=grid_size, **cfg)
    if uniform_tile is not None:
        kwargs["uniform_tile"] = uniform_tile
    if uniform_gap is not None:
        kwargs["uniform_gap"] = uniform_gap
    if shape_gap is not None:
        kwargs["shape_gap"] = shape_gap
    if barrier_count is not None:
        kwargs["barrier_count"] = barrier_count
    if barrier_thickness is not None:
        kwargs["barrier_thickness"] = barrier_thickness
    if gates_per_barrier is not None:
        kwargs["gates_per_barrier"] = gates_per_barrier
    if gate_width is not None:
        kwargs["gate_width"] = gate_width

    if barrier_span_ratio is not None:
        kwargs["barrier_span_ratio"] = barrier_span_ratio
    if allow_horizontal_barriers is not None:
        kwargs["allow_horizontal_barriers"] = allow_horizontal_barriers
    if diversity_overlap_max is not None:
        kwargs["diversity_overlap_max"] = diversity_overlap_max
    if diversity_attempts is not None:
        kwargs["diversity_attempts"] = diversity_attempts

    grid, start, goal = make_big_tetromino_map_diverse(**kwargs)
    _clear_radius(grid, start, cfg["clearance"] + cfg["shape_scale"] // 2)
    _clear_radius(grid, goal, cfg["clearance"] + cfg["shape_scale"] // 2)
    return grid, start, goal
