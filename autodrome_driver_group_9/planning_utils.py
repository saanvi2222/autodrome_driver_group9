"""Pure (ROS-free) global-planning and pure-pursuit helpers.

Everything here works on plain NumPy arrays / Python lists so it can be
unit-tested and simulated offline without ROS.

Conventions
-----------
* World coordinates are metres in the ``map`` frame.
* Grid cells are (row, col); row follows +y, col follows +x of the map
  origin (nav_msgs/OccupancyGrid, row-major).
* ``blocked`` = obstacle OR unknown OR within the inflation radius.
* ``dyn_mask`` = temporary overlay of live obstacles (set_dynamic); it is
  checked in addition to ``blocked`` by every free-space test and by A*.
"""

import heapq
import math

import numpy as np
from scipy.ndimage import distance_transform_edt


# ----------------------------------------------------------------------
# Centerline
# ----------------------------------------------------------------------

def load_centerline(path):
    """Read x, y from the AUTODROME centerline CSV.

    Skips comments / header rows and drops the repeated closing point.
    """
    points = []
    with open(path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = [p.strip() for p in line.split(',')]
            try:
                points.append((float(parts[0]), float(parts[1])))
            except (ValueError, IndexError):
                continue
    arr = np.array(points, dtype=float)
    if len(arr) > 1 and np.allclose(arr[0], arr[-1]):
        arr = arr[:-1]
    if len(arr) < 10:
        raise ValueError(f'Centerline has only {len(arr)} points.')
    return arr


class CenterlineProgress:
    """Monotonic progress along a closed centerline.

    The first call localises globally (nearest point). Later calls only
    search a window [-back, +ahead] around the current index so that a
    geometrically close but different part of the lap is never chosen,
    and progress never moves backwards.
    """

    def __init__(self, centerline, back_m=2.0, ahead_m=10.0,
                 max_offtrack_m=4.0, recover_m=25.0):
        self.cl = np.asarray(centerline, dtype=float)
        self.n = len(self.cl)
        d = np.diff(np.vstack([self.cl, self.cl[:1]]), axis=0)
        seg = np.hypot(d[:, 0], d[:, 1])
        self.spacing = float(np.median(seg))
        self.lap_length = float(seg.sum())
        self.back = max(1, int(back_m / self.spacing))
        self.ahead = max(1, int(ahead_m / self.spacing))
        self.max_offtrack = max_offtrack_m
        self.recover = max(self.ahead, int(recover_m / self.spacing))
        self.reset()

    def reset(self):
        self.idx = None
        self.start_idx = None
        self.advanced = 0          # centerline points advanced since start
        self.offtrack = False

    def update(self, x, y):
        cl = self.cl
        if self.idx is None:
            d = np.hypot(cl[:, 0] - x, cl[:, 1] - y)
            self.idx = int(np.argmin(d))
            self.start_idx = self.idx
            self.advanced = 0
            return self.idx

        offsets = np.arange(-self.back, self.ahead + 1)
        idxs = (self.idx + offsets) % self.n
        d = np.hypot(cl[idxs, 0] - x, cl[idxs, 1] - y)
        k = int(np.argmin(d))
        if d[k] > self.max_offtrack:
            # Outside the window. If updates lagged (slow machine) the car
            # may simply have driven past it: look further ahead along the
            # lap, never backwards or anywhere else on the track.
            fwd = np.arange(self.ahead + 1, self.recover + 1)
            fidx = (self.idx + fwd) % self.n
            fd = np.hypot(cl[fidx, 0] - x, cl[fidx, 1] - y)
            j = int(np.argmin(fd))
            if fd[j] > self.max_offtrack:
                self.offtrack = True       # really off track: hold
                return self.idx
            self.offtrack = False
            self.advanced += int(fwd[j])
            self.idx = int(fidx[j])
            return self.idx
        self.offtrack = False
        if offsets[k] > 0:
            self.advanced += int(offsets[k])
            self.idx = int(idxs[k])
        return self.idx

    def fraction(self):
        return self.advanced / float(self.n)

    def index_ahead(self, dist_m):
        return (self.idx + int(round(dist_m / self.spacing))) % self.n


# ----------------------------------------------------------------------
# Occupancy grid
# ----------------------------------------------------------------------

class GridMap:
    """Inflated occupancy grid + clearance cost for A*, with a temporary
    dynamic-obstacle overlay."""

    def __init__(self, data, width, height, resolution, origin_x,
                 origin_y, origin_yaw=0.0, inflation_radius=0.40,
                 preferred_clearance=1.2, clearance_weight=4.0):
        if resolution <= 0:
            raise ValueError('Map resolution must be positive.')
        if inflation_radius < 0:
            raise ValueError('Inflation radius cannot be negative.')
        grid = np.asarray(data, dtype=np.int16).reshape((height, width))
        self.width = int(width)
        self.height = int(height)
        self.res = float(resolution)
        self.ox = float(origin_x)
        self.oy = float(origin_y)
        self.oyaw = float(origin_yaw)
        self._c = math.cos(self.oyaw)
        self._s = math.sin(self.oyaw)
        self.inflation_radius = float(inflation_radius)

        self.occupied = grid != 0          # 100 and unknown (-1)
        if self.occupied.any():
            self.clearance = distance_transform_edt(
                ~self.occupied, sampling=self.res)
        else:
            self.clearance = np.full(grid.shape, 1e6)
        self.blocked = self.occupied | (self.clearance <= inflation_radius)

        # Extra step-cost multiplier: cells closer than the preferred
        # clearance cost more, so A* keeps away from walls/blocks.
        pref = max(preferred_clearance, inflation_radius + 1e-3)
        pen = np.clip((pref - self.clearance) / pref, 0.0, 1.0) ** 2
        self.cost_mult = 1.0 + clearance_weight * pen

        # Flat Python lists are much faster to index inside the A* loop.
        self.blocked_flat = self.blocked.ravel().tolist()
        self.cost_flat = self.cost_mult.ravel().tolist()

        # Dynamic overlay: bool mask for numpy tests, flat-index set for A*.
        self.dyn_mask = np.zeros_like(self.blocked)
        self.dyn_flat = frozenset()

    # -- dynamic overlay -----------------------------------------------
    def set_dynamic(self, xy, radius):
        """Replace the overlay with disks of ``radius`` around world points."""
        self.dyn_mask[:] = False
        xy = np.asarray(xy, dtype=float).reshape(-1, 2)
        if len(xy) == 0:
            self.dyn_flat = frozenset()
            return
        k = max(1, int(math.ceil(radius / self.res)))
        dr, dc = np.mgrid[-k:k + 1, -k:k + 1]
        m = dr ** 2 + dc ** 2 <= k * k
        dr, dc = dr[m], dc[m]
        r, c = self.world_to_grid_np(xy)
        rr = np.clip((r[:, None] + dr[None]).ravel(), 0, self.height - 1)
        cc = np.clip((c[:, None] + dc[None]).ravel(), 0, self.width - 1)
        self.dyn_mask[rr, cc] = True
        self.dyn_flat = frozenset((rr * self.width + cc).tolist())

    def clear_dynamic(self):
        self.dyn_mask[:] = False
        self.dyn_flat = frozenset()

    # -- coordinate conversion (supports a rotated origin) -------------
    def world_to_grid(self, x, y):
        dx, dy = x - self.ox, y - self.oy
        lx = self._c * dx + self._s * dy
        ly = -self._s * dx + self._c * dy
        return int(math.floor(ly / self.res)), int(math.floor(lx / self.res))

    def world_to_grid_np(self, xy):
        dx = xy[:, 0] - self.ox
        dy = xy[:, 1] - self.oy
        lx = self._c * dx + self._s * dy
        ly = -self._s * dx + self._c * dy
        return (np.floor(ly / self.res).astype(int),
                np.floor(lx / self.res).astype(int))

    def grid_to_world(self, row, col):
        lx = (col + 0.5) * self.res
        ly = (row + 0.5) * self.res
        return (self.ox + self._c * lx - self._s * ly,
                self.oy + self._s * lx + self._c * ly)

    def in_bounds(self, row, col):
        return 0 <= row < self.height and 0 <= col < self.width

    def is_free(self, row, col):
        if not self.in_bounds(row, col):
            return False
        i = row * self.width + col
        return not self.blocked_flat[i] and i not in self.dyn_flat

    def points_free(self, xy, use_blocked=True):
        """Bool array: is each world point in a free (non-inflated) cell."""
        r, c = self.world_to_grid_np(np.asarray(xy, dtype=float))
        ok = (r >= 0) & (r < self.height) & (c >= 0) & (c < self.width)
        out = np.zeros(len(r), dtype=bool)
        m = self.blocked if use_blocked else self.occupied
        out[ok] = ~(m[r[ok], c[ok]] | self.dyn_mask[r[ok], c[ok]])
        return out

    def nearest_free_cell(self, cell, max_dist_m):
        """Closest free cell to ``cell`` within max_dist_m, or None."""
        r0, c0 = cell
        if self.is_free(r0, c0):
            return cell
        k = max(1, int(math.ceil(max_dist_m / self.res)))
        r_lo, r_hi = max(0, r0 - k), min(self.height, r0 + k + 1)
        c_lo, c_hi = max(0, c0 - k), min(self.width, c0 + k + 1)
        if r_lo >= r_hi or c_lo >= c_hi:
            return None
        win = ~(self.blocked[r_lo:r_hi, c_lo:c_hi]
                | self.dyn_mask[r_lo:r_hi, c_lo:c_hi])
        if not win.any():
            return None
        rr, cc = np.nonzero(win)
        rr = rr + r_lo
        cc = cc + c_lo
        d2 = (rr - r0) ** 2 + (cc - c0) ** 2
        j = int(np.argmin(d2))
        if d2[j] > k * k:
            return None
        return int(rr[j]), int(cc[j])


# ----------------------------------------------------------------------
# A*
# ----------------------------------------------------------------------

_SQ2 = math.sqrt(2.0)
_NEIGHBORS = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
              (-1, -1, _SQ2), (-1, 1, _SQ2), (1, -1, _SQ2), (1, 1, _SQ2)]


def astar(grid, start, goal, max_expansions=200000, heuristic_weight=1.0):
    """8-connected A* on the inflated grid with clearance-weighted cost.

    Step cost = move length * cost multiplier of the entered cell, so the
    Euclidean heuristic (multiplier >= 1) is admissible. heuristic_weight > 1
    gives weighted A*: far fewer expansions, path cost <= weight * optimal.
    Returns (list of (row, col), expansions) or (None, expansions).
    """
    W = grid.width
    H = grid.height
    blocked = grid.blocked_flat
    dyn = grid.dyn_flat
    cost = grid.cost_flat
    sr, sc = start
    gr, gc = goal
    if not grid.is_free(sr, sc) or not grid.is_free(gr, gc):
        return None, 0

    s = sr * W + sc
    g_goal = gr * W + gc
    g_score = {s: 0.0}
    came = {}
    closed = set()
    w = float(heuristic_weight)
    open_heap = [(w * math.hypot(sr - gr, sc - gc), 0.0, s)]
    exp = 0

    while open_heap:
        _, g, cur = heapq.heappop(open_heap)
        if cur in closed:
            continue
        if cur == g_goal:
            break
        closed.add(cur)
        exp += 1
        if exp > max_expansions:
            return None, exp
        r, c = divmod(cur, W)
        for dr, dc, step in _NEIGHBORS:
            nr = r + dr
            nc = c + dc
            if nr < 0 or nr >= H or nc < 0 or nc >= W:
                continue
            n = nr * W + nc
            if blocked[n] or n in closed or n in dyn:
                continue
            if dr and dc:  # no corner cutting
                a = r * W + nc
                b = nr * W + c
                if blocked[a] or blocked[b] or a in dyn or b in dyn:
                    continue
            ng = g + step * cost[n]
            if ng < g_score.get(n, math.inf):
                g_score[n] = ng
                came[n] = cur
                heapq.heappush(
                    open_heap, (ng + w * math.hypot(nr - gr, nc - gc), ng, n))
    else:
        return None, exp

    if g_goal not in g_score:
        return None, exp
    path = [g_goal]
    while path[-1] != s:
        path.append(came[path[-1]])
    path.reverse()
    return [divmod(i, W) for i in path], exp


# ----------------------------------------------------------------------
# Path geometry
# ----------------------------------------------------------------------

def path_length(xy):
    if len(xy) < 2:
        return 0.0
    d = np.diff(xy, axis=0)
    return float(np.hypot(d[:, 0], d[:, 1]).sum())


def resample(xy, ds):
    """Resample a polyline to (approximately) uniform spacing ds."""
    xy = np.asarray(xy, dtype=float)
    if len(xy) < 2:
        return xy.copy()
    d = np.hypot(*np.diff(xy, axis=0).T)
    s = np.concatenate([[0.0], np.cumsum(d)])
    if s[-1] < 1e-9:
        return xy[:1].copy()
    n = max(2, int(math.ceil(s[-1] / ds)) + 1)
    t = np.linspace(0.0, s[-1], n)
    return np.column_stack([np.interp(t, s, xy[:, 0]),
                            np.interp(t, s, xy[:, 1])])


def curvature(xy, span_m=0.3, ds=None):
    """Unsigned Menger curvature at each point using neighbours ~span_m away."""
    xy = np.asarray(xy, dtype=float)
    n = len(xy)
    k = np.zeros(n)
    if n < 3:
        return k
    if ds is None:
        ds = max(path_length(xy) / (n - 1), 1e-6)
    h = max(1, int(round(span_m / ds)))
    i = np.arange(n)
    a = xy[np.clip(i - h, 0, n - 1)]
    b = xy
    c = xy[np.clip(i + h, 0, n - 1)]
    ab = np.hypot(*(b - a).T)
    bc = np.hypot(*(c - b).T)
    ca = np.hypot(*(a - c).T)
    cross = np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1])
                   - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))
    den = ab * bc * ca
    ok = den > 1e-12
    k[ok] = 2.0 * cross[ok] / den[ok]
    return k


def _interior_max(k, edge):
    if len(k) > 2 * edge + 1:
        k = k[edge:-edge]
    return float(k.max()) if len(k) else 0.0


def smooth_path(xy, grid, kappa_max, ds=0.1, w_data=0.02, w_smooth=0.45,
                max_iters=300, check_every=10):
    """Smooth an A* polyline until its curvature is drivable.

    Iterative Laplacian smoothing (endpoints fixed) with a weak pull back
    to the original. After each step every moved point is re-checked
    against the inflated map; a point that would enter a blocked cell is
    kept where it was, so the result is always collision-free with
    respect to the inflated map (the spacing ds <= map resolution-ish keeps
    segments between checked points inside the free space).

    Returns (smoothed_xy, info dict).
    """
    p = resample(xy, ds)
    info = {'iters': 0, 'max_kappa_raw': 0.0, 'max_kappa': 0.0,
            'feasible': True}
    if len(p) < 5:
        return p, info
    orig = p.copy()
    # The fixed endpoints (car position, goal) may have a kink that
    # smoothing cannot remove; judge feasibility on the interior only.
    edge = max(1, int(round(0.3 / ds)))
    info['max_kappa_raw'] = _interior_max(curvature(p, ds=ds), edge)
    it = 0
    for it in range(1, max_iters + 1):
        lap = p[:-2] + p[2:] - 2.0 * p[1:-1]
        new_mid = (p[1:-1] + w_data * (orig[1:-1] - p[1:-1])
                   + w_smooth * lap)
        ok = grid.points_free(new_mid)
        p[1:-1][ok] = new_mid[ok]
        if it % check_every == 0:
            if _interior_max(curvature(p), edge) <= kappa_max:
                break
    p = resample(p, ds)
    # Final safety net: never return a path through blocked cells.
    if not grid.points_free(p).all():
        p = resample(xy, ds)
    info['iters'] = it
    info['max_kappa'] = _interior_max(curvature(p, ds=ds), edge)
    info['feasible'] = info['max_kappa'] <= kappa_max * 1.05
    return p, info


# ----------------------------------------------------------------------
# Pure pursuit
# ----------------------------------------------------------------------

def closest_index(path, x, y):
    d = np.hypot(path[:, 0] - x, path[:, 1] - y)
    i = int(np.argmin(d))
    return i, float(d[i])


def signed_cross_track(path, i, x, y):
    """Signed lateral error (+ left of path direction)."""
    n = len(path)
    if n < 2:
        return 0.0
    j = min(i + 1, n - 1)
    a = path[i] if j != i else path[i - 1]
    b = path[j] if j != i else path[i]
    t = b - a
    nt = math.hypot(t[0], t[1])
    if nt < 1e-9:
        return 0.0
    return float((t[0] * (y - a[1]) - t[1] * (x - a[0])) / nt)


def lookahead_point(path, i0, x, y, ld):
    """First path point at or after i0 that is >= ld away (interpolated).

    Falls back to the last point if the path is shorter than ld.
    """
    n = len(path)
    prev = path[i0]
    prev_d = math.hypot(prev[0] - x, prev[1] - y)
    for j in range(i0 + 1, n):
        q = path[j]
        dq = math.hypot(q[0] - x, q[1] - y)
        if dq >= ld:
            # Linear interpolation between prev and q on distance.
            if dq - prev_d > 1e-9:
                t = (ld - prev_d) / (dq - prev_d)
                t = min(max(t, 0.0), 1.0)
            else:
                t = 1.0
            return prev + t * (q - prev), j
        prev, prev_d = q, dq
    return path[-1].copy(), n - 1


def pure_pursuit_steer(x, y, yaw, target, wheelbase):
    """Classic pure pursuit from the rear axle: delta = atan(2 L sin(a)/ld)."""
    dx = target[0] - x
    dy = target[1] - y
    lx = math.cos(yaw) * dx + math.sin(yaw) * dy
    ly = -math.sin(yaw) * dx + math.cos(yaw) * dy
    ld2 = lx * lx + ly * ly
    if ld2 < 1e-6:
        return 0.0
    kappa = 2.0 * ly / ld2
    return math.atan(wheelbase * kappa)


def speed_limit_from_path(path, i0, v_max, a_lat, a_dec, horizon_m,
                          v_min=0.0, ds=None):
    """Curvature speed limit looking ahead, with braking feasibility.

    v(s_j) <= sqrt(a_lat / kappa_j); the car must be able to slow from
    the current point to each future limit: v0 <= sqrt(v_j^2 + 2 a_dec s_j).
    """
    seg = path[i0:]
    if len(seg) < 3:
        return v_max
    if ds is None:
        ds = max(path_length(seg) / (len(seg) - 1), 1e-6)
    m = min(len(seg), int(horizon_m / ds) + 3)
    seg = seg[:m]
    kap = curvature(seg, ds=ds)
    v_curve = np.sqrt(a_lat / np.maximum(kap, 1e-6))
    v_curve = np.minimum(v_curve, v_max)
    s = np.arange(len(seg)) * ds
    v_allow = np.sqrt(v_curve ** 2 + 2.0 * a_dec * s)
    return float(max(v_min, min(v_max, v_allow.min())))


def arc_obstacle_distance(px, py, kappa, half_width):
    """Arc-length distance along a constant-curvature path to the nearest
    point whose lateral offset from that path is < half_width.

    px, py are obstacle points in the vehicle frame (x forward, y left),
    already expressed relative to the rear axle. Returns inf if none.
    """
    px = np.asarray(px, dtype=float)
    py = np.asarray(py, dtype=float)
    if px.size == 0:
        return math.inf
    if abs(kappa) < 1e-3:
        m = (px > 0.0) & (np.abs(py) < half_width)
        return float(px[m].min()) if m.any() else math.inf
    R = 1.0 / kappa                       # signed, centre at (0, R)
    dx = px
    dy = py - R
    r = np.hypot(dx, dy)
    lateral = np.abs(r - abs(R))
    # Angle travelled from the car to the point around the centre.
    ang = np.arctan2(dx, -dy) if R > 0 else np.arctan2(dx, dy)
    ang = np.mod(ang, 2.0 * math.pi)
    m = (lateral < half_width) & (ang < math.pi)   # ahead, first half turn
    if not m.any():
        return math.inf
    return float((ang[m] * abs(R)).min())


# ----------------------------------------------------------------------
# Vehicle parameters (/car_N/vehicle_parameters, JSON string)
# ----------------------------------------------------------------------

def _flatten(obj, prefix=''):
    out = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.update(_flatten(v, f'{prefix}{k}.'.lower()))
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        out[prefix.rstrip('.')] = float(obj)
    return out


def parse_vehicle_parameters(text):
    """Best-effort extraction of wheelbase and steering limit.

    The exact JSON key names are not documented, so keys are matched by
    substring. Returns a dict with any of: 'wheelbase', 'max_steer',
    'length', 'width', 'max_speed'. Values that look implausible are
    dropped so the node falls back to its configured parameters.
    """
    import json
    flat = _flatten(json.loads(text))
    res = {}
    for k, v in flat.items():
        leaf = k.split('.')[-1]
        if 'wheelbase' in leaf and 0.1 < v < 2.0:
            res['wheelbase'] = v
        elif ('steer' in leaf and ('max' in leaf or 'limit' in leaf)
              and not any(w in leaf for w in ('rate', 'vel', 'speed'))):
            if 'deg' in leaf:
                v = math.radians(v)
            if 0.05 < v < 1.0:
                res['max_steer'] = v
        elif leaf in ('length', 'length_m', 'footprint_length') or \
                ('length' in leaf and 'foot' in k):
            if 0.1 < v < 3.0:
                res['length'] = v
        elif leaf in ('width', 'width_m', 'footprint_width') or \
                ('width' in leaf and 'foot' in k):
            if 0.1 < v < 2.0:
                res['width'] = v
        elif 'speed' in leaf and 'max' in leaf and 0.5 < v < 100:
            res['max_speed'] = v
    return res
