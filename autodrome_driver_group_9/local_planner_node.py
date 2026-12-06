"""Local planner: sampled trajectory rollouts around the global path.

Each cycle samples lateral-offset rollouts in the Frenet frame of
/car_N/global_path (s along path, d lateral, quintic smoothstep in d),
rejects those that hit the inflated static map, LiDAR-detected dynamic
obstacles, or exceed the curvature limit, and publishes the cheapest one.

Subscribes
  /car_N/global_path, /car_N/scan, /car_N/odom, /car_N/vehicle_parameters,
  /map,
  TF map -> car_N/base_link, map -> lidar frame

Publishes
  /car_N/local_path    nav_msgs/Path in 'map' (consumed by pure_pursuit)
  /car_N/speed_cap     std_msgs/Float32 (m/s; 0 = yield, 99 = no cap)
  /car_N/local_status  std_msgs/String (JSON)
  /car_N/blocked_obstacles  geometry_msgs/PoseArray in 'map': live hits
                       sent to the global planner when blocked too long

The global path is the route; every rollout is an offset of it that
returns to it, so the local choice cannot wander into a dead end.
"""

import json
import math
import time

import numpy as np
from scipy.spatial import cKDTree

import rclpy
from rclpy.clock import Clock, ClockType
from rclpy.node import Node
from rclpy.qos import (QoSProfile, ReliabilityPolicy, DurabilityPolicy,
                       qos_profile_sensor_data)
from rclpy.time import Time

from geometry_msgs.msg import Pose, PoseArray, PoseStamped
from nav_msgs.msg import Odometry, OccupancyGrid, Path
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Float32, String
from tf2_ros import Buffer, TransformListener

from .planning_utils import (GridMap, closest_index, curvature,
                             parse_vehicle_parameters, signed_cross_track)

NO_CAP = 99.0


def yaw_from_quat(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                      1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def smootherstep(t):
    t = np.clip(t, 0.0, 1.0)
    return t ** 3 * (10.0 - 15.0 * t + 6.0 * t * t)


# ----------------------------------------------------------------------
# ROS-free core
# ----------------------------------------------------------------------

class LocalPlannerCore:
    """Rollout generation, feasibility checks, ranking and speed cap."""

    DEFAULTS = dict(
        d_max=1.2,            # max lateral offset from global path (m)
        n_lateral=13,         # number of offset rollouts
        max_len=9.0,          # rollout length along the path (m)
        s_trans_min=1.5,      # distance to reach the offset: min + gain*v
        s_trans_gain=0.6,
        s_trans_max=3.5,
        s_hold=1.5,           # distance held at the offset (m)
        s_return=3.0,         # distance to blend back onto the path (m)
        s_skip=0.5,           # ignore collisions this close to the car (m)
        r_safe=0.42,          # min centre-to-obstacle distance (m)
        r_pref=1.0,           # distance above which no cost / cap applies
        wall_pref=0.8,        # preferred static clearance (m)
        query_range=6.0,      # dynamic points considered (m)
        kappa_max=1.15,       # set from wheelbase / steering limit
        v_pass_min=0.8,       # speed when passing at r_safe (m/s)
        v_pass_max=8.0,       # speed when passing at r_pref (m/s)
        a_dec=1.8,
        w_offset=1.0,
        w_change=0.6,
        w_dyn=3.0,
        w_wall=1.0,
        w_curv=0.3,
    )

    def __init__(self, **params):
        self.p = dict(self.DEFAULTS)
        self.p.update(params)
        self.prev_d = 0.0

    def reset(self):
        self.prev_d = 0.0

    def plan(self, x, y, v, ref, grid, dyn):
        """ref: Nx2 global path (map); dyn: Mx2 dynamic points (map) or None.

        Returns dict with ok, path, d_end, speed_cap, n_feasible, d_min,
        reason.
        """
        p = self.p
        out = dict(ok=False, path=None, d_end=None, speed_cap=0.0,
                   n_feasible=0, n_dyn_blocked=0, d_min=math.inf,
                   ref_blocked=False, reason='')
        if ref is None or len(ref) < 5:
            out['reason'] = 'no reference path'
            return out

        # Reference segment ahead of the car with arc length s.
        i0, _ = closest_index(ref, x, y)
        d0 = signed_cross_track(ref, i0, x, y)
        seg = ref[i0:]
        s = np.concatenate(
            [[0.0], np.cumsum(np.hypot(*np.diff(seg, axis=0).T))])
        m = int(np.searchsorted(s, p['max_len'])) + 1
        seg, s = seg[:m], s[:m]
        if len(seg) < 8:
            out['reason'] = 'reference too short'
            return out

        # Left normals of the reference.
        tan = np.gradient(seg, axis=0)
        tan /= np.maximum(np.hypot(tan[:, 0], tan[:, 1]), 1e-9)[:, None]
        nrm = np.column_stack([-tan[:, 1], tan[:, 0]])

        # Lateral profiles: d0 -> end offset -> hold -> back to 0.
        ends = np.linspace(-p['d_max'], p['d_max'], int(p['n_lateral']))
        s_tr = float(np.clip(p['s_trans_min'] + p['s_trans_gain'] * v,
                             p['s_trans_min'], p['s_trans_max']))
        rise = smootherstep(s / s_tr)
        fall = smootherstep((s - s_tr - p['s_hold']) / p['s_return'])
        lat = (d0 + (ends[:, None] - d0) * rise[None]) * (1.0 - fall[None])
        pts = seg[None] + lat[..., None] * nrm[None]
        K, M = lat.shape
        flat = pts.reshape(-1, 2)
        far = s >= p['s_skip']

        # Static check against the inflated map.
        free = grid.points_free(flat).reshape(K, M)
        static_ok = (free | ~far[None]).all(axis=1)

        # Dynamic check: distance of every rollout point to LiDAR hits.
        dist = np.full((K, M), np.inf)
        ref_clear = math.inf
        if dyn is not None and len(dyn):
            tree = cKDTree(dyn)
            dd, _ = tree.query(flat, distance_upper_bound=p['query_range'])
            dist = dd.reshape(K, M)
            dr, _ = tree.query(seg[far], distance_upper_bound=p['query_range'])
            ref_clear = float(dr.min()) if len(dr) else math.inf
        dyn_ok = ((dist > p['r_safe']) | ~far[None]).all(axis=1)

        # Curvature of each rollout, ignoring the first/last 0.5 m (the
        # start is pinned to the car, the end is the reference's end).
        edge = max(3, int(round(0.5 / max(s[-1] / (M - 1), 1e-6))))
        kap = np.array([curvature(c)[edge:-edge].max() if M > 2 * edge + 2
                        else 0.0 for c in pts])
        kin_ok = kap <= p['kappa_max'] * 1.05

        feasible = static_ok & dyn_ok & kin_ok
        out['n_feasible'] = int(feasible.sum())
        out['n_dyn_blocked'] = int((~dyn_ok).sum())
        # Live obstacle on or near the global route: ask the global planner
        # to route around it, and keep asking while it stays near the route
        # (otherwise the overlay expires and the route snaps back through
        # it). Lateral offsets alone cannot do this, because every global
        # replan starts at the car and so resets the offset.
        out['ref_blocked'] = bool(ref_clear < p['r_pref'])

        # Cost: stay near the path, stay put, keep clear, stay smooth.
        d_min = np.where(far[None], dist, np.inf).min(axis=1)
        pen_dyn = np.clip((p['r_pref'] - d_min)
                          / (p['r_pref'] - p['r_safe']), 0.0, 1.0)
        r, c = grid.world_to_grid_np(flat)
        r = np.clip(r, 0, grid.height - 1)
        c = np.clip(c, 0, grid.width - 1)
        clr = grid.clearance[r, c].reshape(K, M)
        pen_wall = np.clip((p['wall_pref'] - clr) / p['wall_pref'],
                           0.0, 1.0).mean(axis=1)
        cost = (p['w_offset'] * np.abs(ends)
                + p['w_change'] * np.abs(ends - self.prev_d)
                + p['w_dyn'] * pen_dyn
                + p['w_wall'] * pen_wall
                + p['w_curv'] * kap / p['kappa_max'])
        cost[~feasible] = np.inf

        if not np.isfinite(cost).any():
            if out['n_dyn_blocked'] == 0:
                # Nothing live in the way: the offsets only fail the static
                # or curvature checks (e.g. a hairpin). The global path is
                # already collision-checked, so follow it unchanged rather
                # than stopping the car.
                self.prev_d = 0.0
                out.update(ok=True, path=seg, d_end=0.0, speed_cap=NO_CAP,
                           reason='fallback: global path')
                return out
            out['reason'] = 'all rollouts blocked'
            return out
        k = int(np.argmin(cost))
        self.prev_d = float(ends[k])

        # Speed cap: pass each obstacle slowly enough, brake in time.
        dk = dist[k]
        near = np.isfinite(dk)
        v_pass = p['v_pass_min'] + (p['v_pass_max'] - p['v_pass_min']) \
            * np.clip((dk - p['r_safe']) / (p['r_pref'] - p['r_safe']),
                      0.0, 1.0)
        v_pass = np.where(near, v_pass, NO_CAP)
        v_allow = np.sqrt(v_pass ** 2 + 2.0 * p['a_dec'] * s)
        out.update(ok=True, path=pts[k], d_end=float(ends[k]),
                   speed_cap=float(min(NO_CAP, v_allow.min())),
                   d_min=float(d_min[k]))
        return out


# ----------------------------------------------------------------------
# ROS node
# ----------------------------------------------------------------------

class LocalPlannerNode(Node):

    def __init__(self):
        super().__init__('local_planner')
        dp = self.declare_parameter
        dp('car_no', 1)
        dp('rate', 20.0)
        dp('path_timeout', 2.0)       # s (wall) since last global path
        dp('scan_timeout', 0.6)
        dp('tf_timeout', 0.5)         # s (sim) age of map->base_link
        dp('blind_speed', 1.0)        # speed cap without a fresh scan
        dp('block_replan_s', 0.0)     # blocked this long -> request replan
        dp('blocked_max_pts', 200)
        dp('inflation_radius', 0.35)
        dp('static_filter_m', 0.15)   # scan hits this close to map walls
        dp('wheelbase', 0.33)
        dp('max_steer', 0.40)
        dp('kappa_margin', 0.9)
        dp('use_vehicle_parameters', True)
        for k, v in LocalPlannerCore.DEFAULTS.items():
            dp(k, v)

        gp = lambda n: self.get_parameter(n).value  # noqa: E731
        self.car_no = int(gp('car_no'))
        if self.car_no not in (1, 2):
            raise ValueError(f'car_no must be 1 or 2, got {self.car_no}')
        ns = f'/car_{self.car_no}'
        self.base_frame = f'car_{self.car_no}/base_link'
        self.wheelbase = float(gp('wheelbase'))
        self.max_steer = min(float(gp('max_steer')), 0.4189)
        self.kappa_margin = float(gp('kappa_margin'))
        self.use_vp = bool(gp('use_vehicle_parameters'))
        self.t = {k: float(gp(k)) for k in (
            'path_timeout', 'scan_timeout', 'tf_timeout', 'blind_speed',
            'static_filter_m', 'block_replan_s')}
        self.blocked_max_pts = int(gp('blocked_max_pts'))

        params = {k: gp(k) for k in LocalPlannerCore.DEFAULTS}
        params['kappa_max'] = self._kappa_max()
        self.core = LocalPlannerCore(**params)

        self.wall = Clock(clock_type=ClockType.STEADY_TIME)
        self.grid = None
        self.global_path = None
        self.global_path_t = None
        self.dyn = None
        self.scan_t = None
        self.speed = 0.0
        self.blocked_since = None
        self.cycle_ms = []
        self.n_cycles = 0

        latched = QoSProfile(depth=1,
                             reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(OccupancyGrid, '/map', self.on_map, latched)
        self.create_subscription(Path, f'{ns}/global_path',
                                 self.on_global_path, 1)
        self.create_subscription(LaserScan, f'{ns}/scan', self.on_scan,
                                 qos_profile_sensor_data)
        self.create_subscription(Odometry, f'{ns}/odom', self.on_odom,
                                 qos_profile_sensor_data)
        self.create_subscription(String, f'{ns}/vehicle_parameters',
                                 self.on_vehicle_params, latched)

        self.path_pub = self.create_publisher(Path, f'{ns}/local_path', 1)
        self.cap_pub = self.create_publisher(Float32, f'{ns}/speed_cap', 1)
        self.status_pub = self.create_publisher(
            String, f'{ns}/local_status', 1)
        self.blocked_pub = self.create_publisher(
            PoseArray, f'{ns}/blocked_obstacles', 1)

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self,
                                             spin_thread=True)

        self.create_timer(1.0 / float(gp('rate')), self.cycle,
                          clock=self.wall)
        self.create_timer(2.0, self.report, clock=self.wall)
        self.get_logger().info(
            f'Local planner for car {self.car_no}: '
            f'{int(gp("n_lateral"))} rollouts, d_max {gp("d_max")} m, '
            f'R_min {1.0 / self._kappa_max():.2f} m.')

    # ------------------------------------------------------------------
    def _kappa_max(self):
        return self.kappa_margin * math.tan(self.max_steer) / self.wheelbase

    def _now_wall(self):
        return self.wall.now().nanoseconds * 1e-9

    def _fresh(self, t, timeout):
        return t is not None and (self._now_wall() - t) <= timeout

    def on_vehicle_params(self, msg):
        if not self.use_vp:
            return
        try:
            vp = parse_vehicle_parameters(msg.data)
        except Exception as e:
            self.get_logger().warning(f'Could not parse vehicle params: {e}')
            return
        if 'wheelbase' in vp:
            self.wheelbase = vp['wheelbase']
        if 'max_steer' in vp:
            self.max_steer = min(self.max_steer, vp['max_steer'])
        self.core.p['kappa_max'] = self._kappa_max()

    def on_map(self, msg):
        info = msg.info
        if info.width <= 0 or info.height <= 0 or \
                len(msg.data) != info.width * info.height:
            self.get_logger().error('Received an invalid map.')
            return
        try:
            self.grid = GridMap(
                msg.data, info.width, info.height, info.resolution,
                info.origin.position.x, info.origin.position.y,
                yaw_from_quat(info.origin.orientation),
                inflation_radius=self.get_parameter('inflation_radius').value)
        except Exception as e:
            self.get_logger().error(f'Map processing failed: {e}')

    def on_odom(self, msg):
        self.speed = float(msg.twist.twist.linear.x)

    def on_global_path(self, msg):
        if msg.header.frame_id not in ('map', ''):
            self.get_logger().error(
                f'global_path must be in map, got {msg.header.frame_id}',
                throttle_duration_sec=5.0)
            return
        self.global_path = np.array(
            [(q.pose.position.x, q.pose.position.y) for q in msg.poses],
            dtype=float).reshape(-1, 2)
        self.global_path_t = self._now_wall()

    def lookup_xyyaw(self, target, source, stamp=None):
        try:
            tf = self.tf_buffer.lookup_transform(
                target, source, stamp if stamp is not None else Time())
        except Exception:
            return None
        t = tf.transform.translation
        return t.x, t.y, yaw_from_quat(tf.transform.rotation), tf.header.stamp

    def on_scan(self, msg):
        if self.grid is None:
            return
        # Lidar pose in map at the scan stamp (latest if not yet available).
        tf = self.lookup_xyyaw('map', msg.header.frame_id,
                               Time.from_msg(msg.header.stamp))
        if tf is None:
            tf = self.lookup_xyyaw('map', msg.header.frame_id)
        if tf is None:
            self.get_logger().warning('LiDAR TF unavailable',
                                      throttle_duration_sec=2.0)
            return
        tx, ty, tyaw, _ = tf

        # Finite in-band returns only; +inf is "nothing within range".
        r = np.asarray(msg.ranges, dtype=float)
        ang = msg.angle_min + msg.angle_increment * np.arange(len(r))
        ok = np.isfinite(r) & (r >= msg.range_min) & (r <= msg.range_max)
        r, ang = r[ok], ang[ok] + tyaw
        pts = np.column_stack([tx + r * np.cos(ang), ty + r * np.sin(ang)])

        # Drop hits explained by the static map (walls, fixed blocks).
        g = self.grid
        rr, cc = g.world_to_grid_np(pts)
        inb = (rr >= 0) & (rr < g.height) & (cc >= 0) & (cc < g.width)
        keep = np.zeros(len(pts), dtype=bool)
        keep[inb] = g.clearance[rr[inb], cc[inb]] > self.t['static_filter_m']
        self.dyn = pts[keep]
        self.scan_t = self._now_wall()

    # ------------------------------------------------------------------
    def cycle(self):
        t0 = time.perf_counter()
        if self.grid is None:
            return
        pose = self.lookup_xyyaw('map', self.base_frame)
        fresh_path = self._fresh(self.global_path_t, self.t['path_timeout'])
        if pose is None or not fresh_path:
            self.core.reset()
            self.blocked_since = None
            return
        age = (self.get_clock().now()
               - Time.from_msg(pose[3])).nanoseconds * 1e-9
        if age > self.t['tf_timeout'] and pose[3].sec != 0:
            return
        x, y, yaw, _ = pose

        # Dynamic points near and ahead of the car, if the scan is fresh.
        scan_ok = self._fresh(self.scan_t, self.t['scan_timeout'])
        dyn = None
        if scan_ok and self.dyn is not None and len(self.dyn):
            dx, dy = self.dyn[:, 0] - x, self.dyn[:, 1] - y
            lx = math.cos(yaw) * dx + math.sin(yaw) * dy
            near = (lx > -0.3) & (np.hypot(dx, dy) < self.core.p['query_range'])
            dyn = self.dyn[near]

        r = self.core.plan(x, y, max(self.speed, 0.0), self.global_path, self.grid, dyn)

        # Publish rollout and cap; yield when nothing is feasible.
        now = self.get_clock().now().to_msg()
        wall = self._now_wall()
        if r['ok']:
            self.blocked_since = None
            cap = r['speed_cap']
            if not scan_ok:
                cap = min(cap, self.t['blind_speed'])
            self.publish_path(r['path'], now)
        else:
            if self.blocked_since is None:
                self.blocked_since = wall
            cap = 0.0
            self.get_logger().warning(
                f'No local path: {r["reason"]}', throttle_duration_sec=1.0)

        # Fully blocked by live obstacles for block_replan_s:
        # send the hits so the global planner routes around them.
        blocked_long = (self.blocked_since is not None
                        and wall - self.blocked_since
                        >= self.t['block_replan_s']
                        and r['n_dyn_blocked'] > 0)
        if blocked_long \
                and dyn is not None and len(dyn):
            self.publish_blocked(dyn, now)
        self.cap_pub.publish(Float32(data=float(cap)))

        self.n_cycles += 1
        if self.n_cycles % 4 == 0:
            self.status_pub.publish(String(data=json.dumps({
                'car_no': self.car_no,
                'state': 'ok' if r['ok'] else 'blocked',
                'reason': r['reason'],
                'd_end': r['d_end'],
                'n_feasible': r['n_feasible'],
                'n_dyn_blocked': r['n_dyn_blocked'],
                'ref_blocked': r['ref_blocked'],
                'speed_cap': cap,
                'blocked_s': (None if self.blocked_since is None
                              else round(wall - self.blocked_since, 2)),
                'scan_fresh': scan_ok,
            })))
        self.cycle_ms.append((time.perf_counter() - t0) * 1000.0)

    def publish_blocked(self, pts, now):
        """Send voxel-downsampled live hits to the global planner."""
        q = np.unique(np.round(pts / 0.1).astype(int), axis=0)
        q = q[:self.blocked_max_pts] * 0.1
        msg = PoseArray()
        msg.header.frame_id = 'map'
        msg.header.stamp = now
        for px, py in q:
            o = Pose()
            o.position.x, o.position.y = float(px), float(py)
            o.orientation.w = 1.0
            msg.poses.append(o)
        self.blocked_pub.publish(msg)

    def publish_path(self, xy, now):
        msg = Path()
        msg.header.frame_id = 'map'
        msg.header.stamp = now
        n = len(xy)
        for i in range(n):
            j, k = min(i + 1, n - 1), max(min(i + 1, n - 1) - 1, 0)
            yaw = math.atan2(xy[j, 1] - xy[k, 1], xy[j, 0] - xy[k, 0])
            ps = PoseStamped()
            ps.header = msg.header
            ps.pose.position.x = float(xy[i, 0])
            ps.pose.position.y = float(xy[i, 1])
            ps.pose.orientation.z = math.sin(yaw / 2.0)
            ps.pose.orientation.w = math.cos(yaw / 2.0)
            msg.poses.append(ps)
        self.path_pub.publish(msg)

    def report(self):
        if self.cycle_ms:
            a = np.array(self.cycle_ms)
            self.get_logger().info(
                f'local planner {a.mean():.2f} ms mean / {a.max():.2f} ms '
                f'max over {len(a)} cycles')
            self.cycle_ms = []

    def destroy_node(self):
        try:
            self.cap_pub.publish(Float32(data=0.0))
        except Exception:
            pass
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = LocalPlannerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
