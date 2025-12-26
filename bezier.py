import numpy as np


def quadratic_bezier(p0, p1, p2, t):
    return (1 - t) ** 2 * p0 + 2 * (1 - t) * t * p1 + t**2 * p2


def smooth_path(path: np.ndarray, samples_per_curve: int = 10) -> np.ndarray:
    """
    Smooth a polyline path using chained quadratic Bezier curves.
    """
    if len(path) < 3:
        return path.copy()
    pts = []
    for i in range(len(path) - 2):
        p0, p1, p2 = path[i], path[i + 1], path[i + 2]
        for s in range(samples_per_curve):
            t = s / float(samples_per_curve)
            pts.append(quadratic_bezier(p0, p1, p2, t))
    pts.append(path[-1])
    return np.vstack(pts)

