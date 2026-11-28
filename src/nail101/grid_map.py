#!/usr/bin/env python3
"""Occupancy grid map from 2D lidar scans.

The cell state is stored as a log-odds value updated with the inverse sensor
model of Thrun et al., Probabilistic Robotics ch. 9. Each observation adds the
same increment the binary Bayes filter (:class:`nail101.filters.binary_bayes_filter`)
uses, so the grid is a field of independent binary Bayes filters - one per cell -
started from a common unknown prior.

Conventions
-----------

- the world frame is the map frame; cell (row, col) is a square of side
  ``resolution`` with its lower-left corner at ``origin``
- column = floor((x - origin_x) / resolution), row = floor((y - origin_y) / resolution)
- a 2D point set is a np.array of shape (N, 2) with columns x, y (metres)
- a pose is (x, y, theta) or a np.array of length 2/3; a length-2 pose is read
  as a position with theta = 0
"""

from dataclasses import dataclass, field
import numpy as np
import matplotlib.pyplot as plt

from nail101.filters import binary_bayes_filter


def pose_to_T(pose):
    """Homogeneous 3x3 transform from a planar pose (x, y, theta).

    Attributes
    ----------

    - pose
        - (x, y) or (x, y, theta); a length-2 pose is read as theta = 0

    Returns
    -------

    - T
        - np.array (3, 3) taking a point in the pose (sensor) frame to the world frame
    """
    p = np.asarray(pose, dtype=float).ravel()
    theta = p[2] if len(p) > 2 else 0.0
    c, s = np.cos(theta), np.sin(theta)
    T = np.eye(3)
    T[:2, :2] = [[c, -s], [s, c]]
    T[:2, 2] = [p[0], p[1]]
    return T


def transform_points(points, T):
    """Applies a homogeneous transform T to (N, 2) points.

    Attributes
    ----------

    - points
        - np.array (N, 2) of x, y

    - T
        - np.array (3, 3) homogeneous transform

    Returns
    -------

    - points_t
        - np.array (N, 2) transformed
    """
    pts = np.atleast_2d(np.asarray(points, dtype=float))
    h = np.column_stack([pts, np.ones(len(pts))])
    return (T @ h.T).T[:, :2]


@dataclass
class GridMap:
    """Occupancy grid map kept as a field of log-odds.

    Attributes
    ----------

    - resolution
        - cell side [m]

    - origin
        - (x, y) world coordinates of the lower-left corner of cell (0, 0)

    - shape
        - (n_rows, n_cols) number of cells

    - bf
        - binary_bayes_filter supplying the log-odds update; the prior term
          bf.l0 is used as the map prior (the value unknown cells start from)

    - l_min, l_max
        - log-odds the cell value is clamped to, so repeated evidence does not
          diverge to infinity (None disables the respective clamp)

    - log_odds
        - np.array (n_rows, n_cols) of cell log-odds of occupancy
    """

    resolution: float
    origin: tuple
    shape: tuple
    bf: binary_bayes_filter
    l_min: float = None
    l_max: float = None
    log_odds: np.array = field(init=False)

    def __post_init__(self):
        self.origin = tuple(float(c) for c in np.asarray(self.origin, dtype=float).ravel()[:2])
        self.shape = (int(self.shape[0]), int(self.shape[1]))
        if self.l_min is None:
            self.l_min = -np.inf
        if self.l_max is None:
            self.l_max = np.inf
        self.log_odds = np.full(self.shape, self.bf.l0, dtype=float)

    # ---- constructors ------------------------------------------------------
    @classmethod
    def from_bounds(cls, bounds, resolution=0.1, p_hit=0.9, p_free=0.3,
                    p_prior=0.5, l_min=-5.0, l_max=5.0, bf=None):
        """Empty map covering a world bounding box.

        Attributes
        ----------

        - bounds
            - (x_min, y_min, x_max, y_max) world extent in metres

        - resolution
            - cell side [m]

        - p_hit
            - p(occupied | a ray ended in the cell)  - the inverse sensor model hit probability

        - p_free
            - p(occupied | a ray passed through the cell)  - the pass-through probability

        - p_prior
            - prior occupancy of an unknown cell (0.5 -> unknown, log-odds 0)

        - l_min, l_max
            - log-odds clamps

        - bf
            - a ready binary_bayes_filter to use instead of p_hit / p_free / p_prior

        Returns
        -------

        - grid
            - GridMap with every cell at the prior log-odds
        """
        if bf is None:
            bf = cls.default_bf(p_hit, p_free, p_prior)
        x_min, y_min, x_max, y_max = (float(c) for c in bounds)
        n_cols = max(1, int(np.ceil((x_max - x_min) / resolution)))
        n_rows = max(1, int(np.ceil((y_max - y_min) / resolution)))
        return cls(resolution=resolution, origin=(x_min, y_min),
                   shape=(n_rows, n_cols), bf=bf, l_min=l_min, l_max=l_max)

    @classmethod
    def from_points(cls, points, resolution=0.1, margin=0.0, **kwargs):
        """Empty map whose bounds are fitted to a 2D point set plus a margin.

        Attributes
        ----------

        - points
            - np.array (N, 2) of x, y used to size the map

        - resolution
            - cell side [m]

        - margin
            - world distance added on every side of the point extent [m]

        - kwargs
            - passed to :meth:`from_bounds` (p_hit, p_free, p_prior, l_min, l_max, bf)

        Returns
        -------

        - grid
            - GridMap covering the points, cells at the prior log-odds
        """
        pts = np.atleast_2d(np.asarray(points, dtype=float))
        if len(pts) == 0:
            raise ValueError("cannot size a grid map from an empty point set")
        lo = pts.min(axis=0) - margin
        hi = pts.max(axis=0) + margin
        return cls.from_bounds((lo[0], lo[1], hi[0], hi[1]), resolution=resolution, **kwargs)

    @staticmethod
    def default_bf(p_hit=0.9, p_free=0.3, p_prior=0.5):
        """Binary Bayes filter of the inverse sensor model.

        The dict entries are the inverse sensor model p(occupied | observation):
        the hit probability for an observation 'hit' and the pass-through
        probability for a 'free' observation; the prior p_prior becomes l0.

        Returns
        -------

        - bf
            - binary_bayes_filter with pxz = {'hit': p_hit, 'free': p_free}
        """
        return binary_bayes_filter(np.log(p_prior / (1 - p_prior)),
                                   {'hit': p_hit, 'free': p_free})

    # ---- coordinate helpers -----------------------------------------------
    def world_to_cell(self, x, y):
        """World coordinates to (row, col); no bounds check.

        Returns
        -------

        - (row, col)
            - integer cell indices (may lie outside the map)
        """
        col = int(np.floor((x - self.origin[0]) / self.resolution))
        row = int(np.floor((y - self.origin[1]) / self.resolution))
        return (row, col)

    def in_bounds(self, row, col):
        """True if (row, col) is a valid cell index."""
        return 0 <= row < self.shape[0] and 0 <= col < self.shape[1]

    def cell_center(self, row, col):
        """World coordinates (x, y) of the centre of cell (row, col)."""
        x = self.origin[0] + (col + 0.5) * self.resolution
        y = self.origin[1] + (row + 0.5) * self.resolution
        return (x, y)

    # ---- log-odds helpers -------------------------------------------------
    def _inc(self, z):
        """The log-odds increment a single observation z adds to a cell.

        Uses the binary Bayes filter update at log-odds 0 so only the added
        evidence (not any accumulated belief) is returned.
        """
        return self.bf.update(0.0, z)

    def _clamp(self, value):
        """Clamps log-odds to the [l_min, l_max] band."""
        return min(max(value, self.l_min), self.l_max)

    # ---- mapping: points -> grid, ray casting -----------------------------
    def insert_points(self, points):
        """Marks the cells containing a 2D point set as occupied.

        The plain points-to-grid conversion: no ray is cast, only the cell a
        point falls into is updated as a hit. Use it to rasterise a point cloud
        when the sensor origin is unknown. Points outside the map are skipped.

        Attributes
        ----------

        - points
            - np.array (N, 2) of x, y in the map frame

        Returns
        -------

        - self
            - the updated grid map (for chaining)
        """
        pts = np.atleast_2d(np.asarray(points, dtype=float))
        inc = self._inc('hit')
        for x, y in pts:
            row, col = self.world_to_cell(x, y)
            if self.in_bounds(row, col):
                self.log_odds[row, col] = self._clamp(self.log_odds[row, col] + inc)
        return self

    def raycast_cells(self, start_xy, end_xy):
        """Walks the grid between two world points (Amanatides & Woo voxel traversal).

        This is the grid ray casting primitive: it returns every cell the line
        segment crosses, from the cell of ``start_xy`` to the cell of ``end_xy``
        (both included when they lie in the map), in order along the ray. Cells
        outside the map are omitted, so a ray that leaves the grid simply ends
        at the border.

        Attributes
        ----------

        - start_xy, end_xy
            - (x, y) world endpoints of the segment

        Returns
        -------

        - cells
            - list of (row, col) inside the map, start-cell first
        """
        sx, sy = start_xy
        ex, ey = end_xy
        r0, c0 = self.world_to_cell(sx, sy)
        r1, c1 = self.world_to_cell(ex, ey)
        # work in continuous cell coordinates
        fx = (sx - self.origin[0]) / self.resolution
        fy = (sy - self.origin[1]) / self.resolution
        tx = (ex - self.origin[0]) / self.resolution
        ty = (ey - self.origin[1]) / self.resolution
        dx, dy = tx - fx, ty - fy
        step_c = 1 if dx > 0 else (-1 if dx < 0 else 0)
        step_r = 1 if dy > 0 else (-1 if dy < 0 else 0)
        # t of the next vertical / horizontal grid line as a fraction of the ray
        # (the distance to that line in cells divided by the cells the ray covers)
        if dx != 0:
            next_v = ((np.floor(fx) + (1 if step_c > 0 else 0)) - fx) / dx if step_c != 0 else np.inf
            t_dx = abs(1.0 / dx)
        else:
            next_v, t_dx = np.inf, np.inf
        if dy != 0:
            next_h = ((np.floor(fy) + (1 if step_r > 0 else 0)) - fy) / dy if step_r != 0 else np.inf
            t_dy = abs(1.0 / dy)
        else:
            next_h, t_dy = np.inf, np.inf
        # a start outside the grid carries no cell to report
        cells = [(r0, c0)] if self.in_bounds(r0, c0) else []
        row, col = r0, c0
        # advance at most the diagonal number of cells to stay finite
        guard = abs(r1 - r0) + abs(c1 - c0) + 2
        while (row, col) != (r1, c1) and guard > 0:
            guard -= 1
            if next_v < next_h:
                col += step_c
                next_v += t_dx
            else:
                row += step_r
                next_h += t_dy
            if self.in_bounds(row, col):
                cells.append((row, col))
        return cells

    def insert_scan(self, points, pose, max_range=None):
        """Builds / updates the map from one scan by casting a ray to each point.

        The standard occupancy grid mapping update: the cell a ray terminates in
        is marked occupied (a 'hit' observation) and the cells it crosses before
        that are marked free (a 'free' observation). A point at (or beyond)
        ``max_range`` is read as a missed return - the ray marks the cells it
        crossed free up to that point but marks no hit cell.

        Attributes
        ----------

        - points
            - np.array (N, 2) of x, y in the sensor frame (the icp_2d_lidar
              scans); world-frame points are obtained through ``pose``

        - pose
            - (x, y, theta) sensor pose in the map frame (theta=0 if omitted);
              a point at the sensor origin is skipped

        - max_range
            - sensor maximum range [m]; endpoints at >= max_range - eps are
              treated as free-space-only rays; None treats every endpoint as a hit

        Returns
        -------

        - self
            - the updated grid map (for chaining)
        """
        pts = np.atleast_2d(np.asarray(points, dtype=float))
        T = pose_to_T(pose)
        origin = np.asarray(T @ np.array([0.0, 0.0, 1.0]))[:2]
        world_pts = transform_points(pts, T)
        inc_hit = self._inc('hit')
        inc_free = self._inc('free')
        eps = 1e-6
        for px, py in world_pts:
            d = np.hypot(px - origin[0], py - origin[1])
            if d < eps:
                continue  # a point at the sensor carries no directional information
            end = (px, py)
            hit = True
            if max_range is not None and d >= max_range - eps:
                # clip the ray to the maximum range, no occupied cell at the end
                s = (max_range - eps) / d
                end = (origin[0] + s * (px - origin[0]), origin[1] + s * (py - origin[1]))
                hit = False
            cells = self.raycast_cells(tuple(origin), end)
            for (row, col) in cells[:-1]:
                self.log_odds[row, col] = self._clamp(self.log_odds[row, col] + inc_free)
            if hit and len(cells) > 0:
                row, col = cells[-1]
                self.log_odds[row, col] = self._clamp(self.log_odds[row, col] + inc_hit)
        return self

    def ray_cast(self, pose, occupied_threshold=0.0, max_range=10.0):
        """Casts rays from a pose into the current map and returns the ranges.

        The map-side counterpart of :meth:`insert_scan`: walks each ray through
        the grid until the first cell whose log-odds is at or above
        ``occupied_threshold``, and reports the distance to its centre (or
        ``max_range`` when nothing occupied is crossed). Useful to predict what
        a sensor would read from a given pose against the built map.

        Attributes
        ----------

        - pose
            - (x, y, theta) sensor pose in the map frame; rays fan out over the
              full circle, one per angular step

        - occupied_threshold
            - log-odds at which a cell counts as occupied (0.0 = belief >= 0.5)

        - max_range
            - ray length cap [m]

        Returns
        -------

        - ranges
            - np.array of measured ranges, one per ray
        """
        num_rays = int(self.shape[0] + self.shape[1])
        p = np.asarray(pose, dtype=float).ravel()
        heading = p[2] if len(p) > 2 else 0.0
        origin = (float(p[0]), float(p[1]))
        ranges = np.zeros(num_rays)
        for k in range(num_rays):
            phi = heading + 2 * np.pi * k / num_rays
            target = (origin[0] + max_range * np.cos(phi), origin[1] + max_range * np.sin(phi))
            r = max_range
            for (row, col) in self.raycast_cells(tuple(origin), target):
                if self.log_odds[row, col] >= occupied_threshold:
                    cx, cy = self.cell_center(row, col)
                    r = np.hypot(cx - origin[0], cy - origin[1])
                    break
            ranges[k] = r
        return ranges

    # ---- reading the map --------------------------------------------------
    def beliefs(self):
        """Belief p(occupied) per cell via the binary Bayes filter.

        Returns
        -------

        - bel
            - np.array (n_rows, n_cols) of probabilities in (0, 1)
        """
        return np.vectorize(self.bf.bel)(self.log_odds)

    def to_binary(self, cutoff=0.0):
        """Two-level threshold of the log-odds map.

        Attributes
        ----------

        - cutoff
            - log-odds separating free (below) from occupied (at or above);
              0.0 is the p = 0.5 cut

        Returns
        -------

        - grid
            - int np.array, 1 = occupied, 0 = free
        """
        return (self.log_odds >= cutoff).astype(int)

    def to_ternary(self, lower=-1.0, upper=1.0):
        """Three-level threshold of the log-odds map: free / unknown / occupied.

        Attributes
        ----------

        - lower, upper
            - log-odds cutoffs; below ``lower`` a cell is free, above ``upper``
              occupied, in between unknown

        Returns
        -------

        - grid
            - int np.array, +1 = occupied, -1 = free, 0 = unknown
        """
        grid = np.zeros(self.shape, dtype=int)
        grid[self.log_odds >= upper] = 1
        grid[self.log_odds < lower] = -1
        return grid

    # ---- plotting ---------------------------------------------------------
    def plot(self, ax=None, cmap='gray', three_level=False, **imshow_kw):
        """Draws the map.

        Attributes
        ----------

        - ax
            - matplotlib axes to draw on; a new figure is made when None

        - cmap
            - colormap for the belief image (ignored when three_level)

        - three_level
            - draw the ternary free/unknown/occupied map instead of the belief image

        Returns
        -------

        - ax
            - the axes with the map drawn
        """
        if ax is None:
            _, ax = plt.subplots()
        if three_level:
            img = self.to_ternary()
        else:
            img = self.beliefs()
        extent = [self.origin[0], self.origin[0] + self.shape[1] * self.resolution,
                  self.origin[1], self.origin[1] + self.shape[0] * self.resolution]
        ax.imshow(img, origin='lower', extent=extent, cmap=cmap,
                  interpolation='nearest', **imshow_kw)
        ax.set_xlabel('x')
        ax.set_ylabel('y')
        ax.set_aspect('equal')
        return ax
