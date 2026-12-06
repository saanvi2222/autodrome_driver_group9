"""ROS-free cores of the global planner and the pure-pursuit controller.

The ROS nodes (global_planner_node.py, pure_pursuit_node.py) only handle
messages, TF, timing and safety supervision; all decisions are made here so
the same code can be simulated offline.
"""

import math
import time

import numpy as np

from .planning_utils import (
    CenterlineProgress, astar, path_length, resample, smooth_path,
    closest_index, signed_cross_track, lookahead_point, pure_pursuit_steer,
    speed_limit_from_path, arc_obstacle_distance)


# ----------------------------------------------------------------------
# Global planner
# ----------------------------------------------------------------------

class GlobalPlannerCore:
    """Receding-horizon A* to advancing centerline goals.

    Each call to plan():
      1. updates monotonic lap progress on the centerline,
      2. picks a goal goal_dist_m ahead (shifting it along the centerline
         if that point is inside a block / inflation),
      3. runs clearance-weighted A* on the inflated occupancy map,
      4. rejects paths that are much longer than the centerline arc to the
         goal (they would leave the main circuit, e.g. into a dead end or
         around to a parallel section),
      5. smooths the path until its curvature fits the car's turning
         radius, re-checking every point against the inflated map.
    """

    DEFAULTS = dict(
        goal_dist_m=8.0,
        goal_shifts_m=(0.0, 0.5, 1.0, 1.5, 2.0, 3.0, -1.5, -3.0, -4.5),
        goal_snap_radius_m=0.6,
        start_snap_radius_m=0.6,
        max_path_ratio=1.6,
        max_path_extra_m=2.0,
        finish_extra_m=0.5,
        kappa_max=1.0,          # set from wheelbase / steering limit
        path_ds=0.1,
        trim_end_m=0.6,        # drop the goal-end kink of the smoothed path
        start_on_centerline=True,  # start A* at the car's centerline point
        max_expansions=150000,
        heuristic_weight=1.5,
        progress_back_m=2.0,
        progress_ahead_m=10.0,
        max_offtrack_m=4.0,
    )

    def __init__(self, centerline, **params):
        self.p = dict(self.DEFAULTS)
        self.p.update(params)
        self.progress = CenterlineProgress(
            centerline, self.p['progress_back_m'],
            self.p['progress_ahead_m'], self.p['max_offtrack_m'])
        self.cl = self.progress.cl
        self.grid = None

    def set_map(self, grid):
        self.grid = grid

    def reset(self):
        self.progress.reset()

    def finished(self):
        n = self.progress.n
        extra = int(round(self.p['finish_extra_m'] / self.progress.spacing))
        return self.progress.idx is not None and \
            self.progress.advanced >= n + extra

    def plan(self, x, y, yaw=None):
        """Returns a dict; 'ok' tells whether 'path' (Nx2, map frame) is new."""
        out = {'ok': False, 'path': None, 'goal': None, 'goal_idx': None,
               'reason': '', 'astar_ms': 0.0, 'total_ms': 0.0,
               'expansions': 0, 'smooth': None}
        t_start = time.perf_counter()
        if self.grid is None:
            out['reason'] = 'no map'
            return out
        g = self.grid
        prog = self.progress
        prog.update(x, y)
        out['progress_idx'] = prog.idx
        out['fraction'] = prog.fraction()
        if self.finished():
            out['reason'] = 'finished'
            return out
        if prog.offtrack:
            out['reason'] = 'far from centerline progress window'

        # Start the search at the centerline point beside the car rather
        # than at the car itself, so the route does not shift sideways with
        # every replan. The local planner measures its lateral offsets from
        # this route and pure pursuit converges onto it. Fall back to the
        # car position if that point is not near free space.
        start = None
        pin_start = True
        cx, cy = self.cl[prog.idx]
        out['start_gap'] = math.hypot(cx - x, cy - y)
        if (self.p['start_on_centerline'] and not prog.offtrack
                and out['start_gap'] < 2.0):
            start = g.nearest_free_cell(g.world_to_grid(cx, cy), 1.0)
            pin_start = start is None
        if start is None:
            start = g.nearest_free_cell(g.world_to_grid(x, y),
                                        self.p['start_snap_radius_m'])
        if start is None:
            out['reason'] = 'start not near free space'
            return out

        tried = 0
        for shift in self.p['goal_shifts_m']:
            ahead = self.p['goal_dist_m'] + shift
            if ahead < 1.0:
                continue
            idx = prog.index_ahead(ahead)
            gx, gy = self.cl[idx]
            goal = g.nearest_free_cell(g.world_to_grid(gx, gy),
                                       self.p['goal_snap_radius_m'])
            if goal is None:
                continue
            tried += 1
            t0 = time.perf_counter()
            cells, exp = astar(g, start, goal, self.p['max_expansions'],
                               self.p['heuristic_weight'])
            out['astar_ms'] += (time.perf_counter() - t0) * 1000.0
            out['expansions'] += exp
            if cells is None:
                continue
            raw = np.array([g.grid_to_world(r, c) for r, c in cells])
            if pin_start:
                raw[0] = (x, y)        # start exactly at the car
            limit = (self.p['max_path_ratio'] * ahead
                     + self.p['max_path_extra_m'])
            if path_length(raw) > limit:
                continue               # leaves the main circuit
            path, info = smooth_path(raw, g, self.p['kappa_max'],
                                     ds=self.p['path_ds'])
            # The goal endpoint is held fixed while smoothing, which can
            # leave a kink in the last few points; consumers (speed
            # profile, local planner curvature checks) should not see it.
            n_trim = int(round(self.p['trim_end_m'] / self.p['path_ds']))
            if len(path) > n_trim + 10:
                path = path[:-n_trim]
            out.update(ok=True, path=path, goal=g.grid_to_world(*goal),
                       goal_idx=idx, smooth=info)
            break
        if not out['ok']:
            out['reason'] = (f'no valid path ({tried} goal candidates)'
                             if tried else 'no free goal candidate')
        out['total_ms'] = (time.perf_counter() - t_start) * 1000.0
        return out


# ----------------------------------------------------------------------
# Pure pursuit
# ----------------------------------------------------------------------

class PurePursuitCore:
    """Pure-pursuit steering + curvature/braking-aware speed.

    Optional safety governor: given obstacle points in the vehicle frame,
    caps speed so the car can stop before anything inside the swept
    corridor of the current steering arc.
    """

    DEFAULTS = dict(
        wheelbase=0.33,
        base_to_rear_axle=0.0,    # base_link origin -> rear axle (m, +back)
        max_steer=0.40,           # operating limit (rad), <= 0.4189
        v_max=4.0,
        v_min=0.5,
        a_lat=4.0,                # lateral-acceleration budget (m/s^2)
        a_dec=1.8,                # planning deceleration (sim: 2 m/s^2 cap)
        ld_min=0.8,
        ld_max=3.0,
        ld_gain=0.35,             # s; Ld = ld_min + ld_gain * v
        cte_slow=0.6,             # start slowing above this cross-track err
        cte_stop=1.5,             # stop above this (path is not trusted)
        safety_enabled=True,
        safety_half_width=0.30,   # 0.20 half car + 0.10 margin
        front_from_base=0.35,     # base_link origin -> front bumper (m)
        safety_margin=0.30,       # stop this far before an obstacle
        safety_a_dec=1.8,
        brake_hysteresis=0.3,     # m/s over v_safe -> command 0 (hard brake)
        sensor_range=5.0,         # LiDAR max range (m)
        cap_to_sensor_range=False,  # never outrun the stopping distance
        end_margin=0.5,           # stop this far before the path end (m)
    )

    def __init__(self, **params):
        self.p = dict(self.DEFAULTS)
        self.p.update(params)
        self.hard_braking = False

    def compute(self, x, y, yaw, v, path, obstacles=None):
        """Returns (speed, steer, debug dict). path: Nx2 in map frame.

        obstacles: (px, py) arrays in the base_link frame, or None.
        """
        p = self.p
        dbg = {}
        if path is None or len(path) < 2:
            dbg['reason'] = 'no path'
            return 0.0, 0.0, dbg
        xr = x - p['base_to_rear_axle'] * math.cos(yaw)
        yr = y - p['base_to_rear_axle'] * math.sin(yaw)

        i0, dist = closest_index(path, xr, yr)
        cte = signed_cross_track(path, i0, xr, yr)
        dbg['cte'] = cte
        ld = min(p['ld_max'], max(p['ld_min'],
                                  p['ld_min'] + p['ld_gain'] * max(v, 0.0)))
        target, _ = lookahead_point(path, i0, xr, yr, ld)
        steer = pure_pursuit_steer(xr, yr, yaw, target, p['wheelbase'])
        steer = max(-p['max_steer'], min(p['max_steer'], steer))
        dbg['ld'] = ld
        dbg['target'] = (float(target[0]), float(target[1]))

        horizon = p['v_max'] ** 2 / (2.0 * p['a_dec']) + ld + 1.0
        v_path = speed_limit_from_path(path, i0, p['v_max'], p['a_lat'],
                                       p['a_dec'], horizon)
        k_cmd = math.tan(steer) / p['wheelbase']
        v_steer = math.sqrt(p['a_lat'] / max(abs(k_cmd), 1e-6))
        speed = min(p['v_max'], v_path, v_steer)

        a = abs(cte)
        if a >= p['cte_stop']:
            speed = 0.0
            dbg['reason'] = 'cross-track error too large'
        elif a > p['cte_slow']:
            f = 1.0 - (a - p['cte_slow']) / (p['cte_stop'] - p['cte_slow'])
            speed = max(p['v_min'], speed * f)

        v_safe = math.inf
        if p['safety_enabled'] and obstacles is not None:
            px, py = obstacles
            px = np.asarray(px) + p['base_to_rear_axle']
            d = arc_obstacle_distance(px, np.asarray(py), k_cmd,
                                      p['safety_half_width'])
            dbg['obstacle_arc_dist'] = d
            # d is measured from the rear axle along the arc.
            free = d - (p['base_to_rear_axle'] + p['front_from_base']
                        + p['safety_margin'])
            v_safe = math.sqrt(2.0 * p['safety_a_dec'] * free) \
                if free > 0 else 0.0
            # A gradual setpoint is rate-limited (2 m/s^2 in the sim); a
            # zero-speed command applies the brakes instead. Latch the hard
            # brake until the car is clearly below the safe speed, otherwise
            # alternating 0 / v_safe commands ramp the setpoint back up.
            if v > v_safe + p['brake_hysteresis']:
                self.hard_braking = True
            elif v <= 0.8 * v_safe or v < 0.05:
                self.hard_braking = False
            if self.hard_braking:
                v_safe = 0.0
            if v_safe < speed:
                dbg['reason'] = ('safety governor: hard brake'
                                 if self.hard_braking else 'safety governor')
            speed = min(speed, v_safe)
        else:
            self.hard_braking = False
        if p['cap_to_sensor_range'] and p['safety_enabled']:
            reach = p['sensor_range'] - (p['base_to_rear_axle']
                                         + p['front_from_base']
                                         + p['safety_margin'])
            speed = min(speed, math.sqrt(2.0 * p['safety_a_dec']
                                         * max(reach, 0.0)))

        if 0.0 < speed < p['v_min'] and v_safe >= p['v_min']:
            speed = p['v_min']

        # Never outrun the path: be able to stop before it ends. A fresh
        # global path reaches several metres ahead, so this only acts when
        # replanning lags (slow machine) or the path really ends.
        rem = float(np.hypot(*np.diff(path[i0:], axis=0).T).sum()) \
            if len(path) - i0 > 1 else 0.0
        v_end = math.sqrt(2.0 * p['a_dec'] * max(rem - p['end_margin'], 0.0))
        if v_end < speed:
            speed = v_end
            dbg['reason'] = 'end of path'
        dbg['path_remaining'] = rem
        dbg.update(v_path=v_path, v_steer=v_steer, v_safe=v_safe)
        return float(speed), float(steer), dbg
