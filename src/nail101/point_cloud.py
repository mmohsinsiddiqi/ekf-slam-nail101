# Point cloud utility functions
import numpy as np

def _cross(o, a):
    return o[0] * a[1] - o[1] * a[0]

def _ray_segment(origin, d, a, b):
    """Nearest positive ray parameter t for origin + t*d hitting segment a->b."""
    v = (b[0] - a[0], b[1] - a[1])
    det = _cross(d, (-v[0], -v[1]))
    if abs(det) < 1e-12:
        return np.inf
    q = (a[0] - origin[0], a[1] - origin[1])
    t = _cross(q, (-v[0], -v[1])) / det
    u = _cross(d, q) / det
    if t > 1e-6 and 0.0 <= u <= 1.0:
        return t
    return np.inf

def _ray_circle(origin, d, c, r):
    """Nearest positive ray parameter t for origin + t*d hitting circle (c, r)."""
    ox, oy = origin[0] - c[0], origin[1] - c[1]
    b = d[0] * ox + d[1] * oy           # dot(d, oc), d is unit
    cc = ox * ox + oy * oy - r * r
    disc = b * b - cc
    if disc < 0:
        return np.inf
    t = -b - np.sqrt(disc)              # nearer intersection
    return t if t > 1e-6 else np.inf

def rectangle_segments(x0, y0, x1, y1):
    """Four closed segments forming an axis-aligned rectangle."""
    p = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    return [(p[i], p[(i + 1) % 4]) for i in range(4)]

def closed_polygon_segments(points):
    """Segments connecting a list of vertices into a closed polygon."""
    n = len(points)
    return [(points[i], points[(i + 1) % n]) for i in range(n)]

def simulate_scan(pose, world, n_rays=540, fov=2 * np.pi,
                  range_std=0.01, dropout=0.05, outlier=0.0,
                  max_range=None, rng=None):
    """Cast a fan of rays from a sensor pose and return an (N,2) sensor-frame scan.

    pose   : (cx, cy, heading)  sensor position + orientation in the world frame
    world  : dict(segments=[(a,b),...], circles=[(c,r),...])
    noise  : range_std = Gaussian ranging noise; dropout = missed rays;
             outlier = spurious returns in front of the true surface
             (dust / reflections), displaced by at most 0.5 m.
    """
    rng = rng or np.random.default_rng(0)
    cx, cy, heading = pose
    R = np.array([[np.cos(heading), -np.sin(heading)],
                  [np.sin(heading),  np.cos(heading)]])
    origin = (cx, cy)
    angles = np.linspace(0.0, fov, n_rays, endpoint=False) - fov / 2.0  # sensor frame

    pts = []
    for ang in angles:
        d_local = np.array([np.cos(ang), np.sin(ang)])
        d_world = R @ d_local                      # unit direction in world frame
        t_best = np.inf
        for a, b in world["segments"]:
            t_best = min(t_best, _ray_segment(origin, d_world, a, b))
        for c, r in world["circles"]:
            t_best = min(t_best, _ray_circle(origin, d_world, c, r))
        if not np.isfinite(t_best):
            continue
        if max_range is not None and t_best > max_range:
            continue
        if rng.random() < dropout:                 # simulate scan dropouts
            continue
        if rng.random() < outlier:                 # spurious return in front of wall
            t_best = max(0.3, t_best - rng.uniform(0.1, 0.5))
        t_noisy = t_best + rng.normal(0.0, range_std)
        p_world = np.array([cx, cy]) + t_noisy * d_world
        p_sensor = R.T @ (p_world - np.array([cx, cy]))  # back to sensor frame
        pts.append(p_sensor)
    return np.asarray(pts)

def pose_to_T(pose):
    """Convert a 2D pose (x, y, heading) to a 4x4 homogeneous transform."""
    cx, cy, h = pose
    c, s = np.cos(h), np.sin(h)
    T = np.eye(4)
    T[:2, :2] = [[c, -s], [s, c]]
    T[:2, 3] = [cx, cy]
    return T

