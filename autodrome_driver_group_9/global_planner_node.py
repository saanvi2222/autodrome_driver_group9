"""Global planner node: occupancy-map A* to advancing centerline goals.

Subscribes
  /map                         nav_msgs/OccupancyGrid   (reliable, transient local)
  /car_N/vehicle_parameters    std_msgs/String (JSON)   (reliable, transient local)
  /car_N/blocked_obstacles     geometry_msgs/PoseArray  live hits from the local
                               planner; stamped as a temporary overlay
  TF  map -> car_N/base_link, map -> car_N/odom

Publishes (all in frame 'map')
  /car_N/global_path           nav_msgs/Path            smoothed, curvature-checked
  /car_N/global_goal           geometry_msgs/PoseStamped
  /car_N/planner_status        std_msgs/String (JSON)   progress / lap / errors
  /car_N/inflated_map          nav_msgs/OccupancyGrid   for RViz
  /car_N/executed_path         nav_msgs/Path            driven trajectory (RViz)
"""

import csv
import json
import math
import os
import time

import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
from rclpy.time import Time

from geometry_msgs.msg import PoseArray, PoseStamped
from nav_msgs.msg import OccupancyGrid, Path
from std_msgs.msg import String
from tf2_ros import Buffer, TransformListener

from ament_index_python.packages import get_package_share_directory

from .planning_utils import GridMap, load_centerline, parse_vehicle_parameters
from .core import GlobalPlannerCore


def yaw_from_quat(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                      1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def quat_from_yaw(yaw):
    return 0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0)


class GlobalPlannerNode(Node):

    def __init__(self):
        super().__init__('global_planner')

        dp = self.declare_parameter
        dp('car_no', 1)
        dp('centerline_path', '~/AUTODROME_Driver/config/centerline.csv')
        dp('inflation_radius', 0.40)
        dp('preferred_clearance', 1.2)
        dp('clearance_weight', 4.0)
        dp('goal_dist_m', 8.0)
        dp('goal_snap_radius_m', 0.6)
        dp('start_snap_radius_m', 0.6)
        dp('max_path_ratio', 1.6)
        dp('finish_extra_m', 0.5)
        dp('plan_period', 0.3)
        dp('heuristic_weight', 1.5)
        dp('tf_timeout', 0.5)
        dp('wheelbase', 0.33)
        dp('max_steer', 0.40)
        dp('kappa_margin', 0.9)
        dp('use_vehicle_parameters', True)
        dp('log_dir', '')
        dp('dyn_inflation', 0.55)     # radius stamped around each live hit (m)
        dp('dyn_hold', 2.0)           # s the overlay lives after a request
        dp('dyn_exclude_r', 0.5)      # ignore hits this close to the car (m)

        gp = lambda n: self.get_parameter(n).value  # noqa: E731
        self.car_no = int(gp('car_no'))
        if self.car_no not in (1, 2):
            raise ValueError(f'car_no must be 1 or 2, got {self.car_no}')
        self.ns = f'/car_{self.car_no}'
        self.base_frame = f'car_{self.car_no}/base_link'
        self.odom_frame = f'car_{self.car_no}/odom'
        self.tf_timeout = float(gp('tf_timeout'))
        self.wheelbase = float(gp('wheelbase'))
        self.max_steer = min(float(gp('max_steer')), 0.4189)
        self.kappa_margin = float(gp('kappa_margin'))
        self.use_vp = bool(gp('use_vehicle_parameters'))

        cl_path = self._find_centerline(gp('centerline_path'))
        centerline = load_centerline(cl_path)
        self.core = GlobalPlannerCore(
            centerline,
            goal_dist_m=float(gp('goal_dist_m')),
            goal_snap_radius_m=float(gp('goal_snap_radius_m')),
            start_snap_radius_m=float(gp('start_snap_radius_m')),
            max_path_ratio=float(gp('max_path_ratio')),
            finish_extra_m=float(gp('finish_extra_m')),
            heuristic_weight=float(gp('heuristic_weight')),
            kappa_max=self._kappa_max())
        self.get_logger().info(
            f'Loaded {len(centerline)} centerline points from {cl_path} '
            f'(lap {self.core.progress.lap_length:.1f} m).')

        # State.
        self.map_msg = None
        self.map_odom = None          # (x, y, yaw) of map->odom, for resets
        self.reset_count = 0
        self.start_pose = None
        self.start_time = None        # sim time when the car first moved
        self.finish_time = None
        self.last_result = None
        self.last_ok_time = None
        self.executed = []
        self.dyn_pts = None           # live hits requested by local planner
        self.dyn_t = None             # sim time of the last request
        self.dyn_applied = False      # overlay currently stamped on the grid

        latched = QoSProfile(depth=1,
                             reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(OccupancyGrid, '/map', self.on_map, latched)
        self.create_subscription(String, f'{self.ns}/vehicle_parameters',
                                 self.on_vehicle_params, latched)
        self.create_subscription(PoseArray, f'{self.ns}/blocked_obstacles',
                                 self.on_blocked, 1)

        self.path_pub = self.create_publisher(Path, f'{self.ns}/global_path', 1)
        self.goal_pub = self.create_publisher(
            PoseStamped, f'{self.ns}/global_goal', 1)
        self.status_pub = self.create_publisher(
            String, f'{self.ns}/planner_status', latched)
        self.inflated_pub = self.create_publisher(
            OccupancyGrid, f'{self.ns}/inflated_map', latched)
        self.exec_pub = self.create_publisher(
            Path, f'{self.ns}/executed_path', 1)

        self.tf_buffer = Buffer()
        # Own thread: /tf traffic from both cars must not starve our callbacks.
        self.tf_listener = TransformListener(self.tf_buffer, self,
                                             spin_thread=True)

        self.log_writer = None
        log_dir = os.path.expanduser(str(gp('log_dir')))
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)
            fn = os.path.join(
                log_dir, f'planner_car{self.car_no}_{int(time.time())}.csv')
            self._log_file = open(fn, 'w', newline='')
            self.log_writer = csv.writer(self._log_file)
            self.log_writer.writerow(
                ['sim_time', 'x', 'y', 'yaw', 'progress', 'ok', 'reason',
                 'astar_ms', 'total_ms', 'expansions', 'path_len_pts',
                 'max_kappa', 'kappa_feasible', 'dyn_overlay'])
            self.get_logger().info(f'Logging planner data to {fn}')

        self.create_timer(float(gp('plan_period')), self.plan_once)
        self.create_timer(1.0, self.publish_executed)
        self.get_logger().info(
            f'Global planner for car {self.car_no}: inflation '
            f'{gp("inflation_radius")} m, goal {gp("goal_dist_m")} m ahead, '
            f'R_min {1.0 / self._kappa_max():.2f} m (with margin).')

    # ------------------------------------------------------------------
    def _find_centerline(self, configured):
        candidates = [os.path.expanduser(str(configured))]
        try:
            share = get_package_share_directory(self.get_name_pkg())
            candidates.append(os.path.join(share, 'config', 'centerline.csv'))
        except Exception:
            pass
        for c in candidates:
            if os.path.isfile(c):
                return c
        raise FileNotFoundError(
            f'Centerline CSV not found; tried {candidates}. Set the '
            f'centerline_path parameter.')

    @staticmethod
    def get_name_pkg():
        return __package__.split('.')[0]

    def _kappa_max(self):
        return self.kappa_margin * math.tan(self.max_steer) / self.wheelbase

    def on_vehicle_params(self, msg):
        self.get_logger().info(f'vehicle_parameters: {msg.data}')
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
        self.get_logger().info(
            f'Using wheelbase {self.wheelbase:.3f} m, steer limit '
            f'{self.max_steer:.3f} rad -> planning R_min '
            f'{1.0 / self._kappa_max():.2f} m.')

    def on_map(self, msg):
        info = msg.info
        if info.width <= 0 or info.height <= 0 or \
                len(msg.data) != info.width * info.height:
            self.get_logger().error('Received an invalid map.')
            return
        q = info.origin.orientation
        try:
            grid = GridMap(
                msg.data, info.width, info.height, info.resolution,
                info.origin.position.x, info.origin.position.y,
                yaw_from_quat(q),
                inflation_radius=self.get_parameter('inflation_radius').value,
                preferred_clearance=self.get_parameter(
                    'preferred_clearance').value,
                clearance_weight=self.get_parameter('clearance_weight').value)
        except Exception as e:
            self.get_logger().error(f'Map processing failed: {e}')
            return
        self.core.set_map(grid)
        self.dyn_applied = False      # new grid has no overlay yet
        self.map_msg = msg
        self.get_logger().info(
            f'Map {info.width}x{info.height} @ {info.resolution} m, origin '
            f'({info.origin.position.x:.2f}, {info.origin.position.y:.2f}); '
            f'free {int((~grid.occupied).sum())}, '
            f'free after inflation {int((~grid.blocked).sum())} cells.')
        out = OccupancyGrid()
        out.header.frame_id = msg.header.frame_id or 'map'
        out.header.stamp = self.get_clock().now().to_msg()
        out.info = info
        out.data = (grid.blocked.astype(np.int8) * 100).ravel().tolist()
        self.inflated_pub.publish(out)

    # ------------------------------------------------------------------
    # Dynamic-obstacle overlay
    # ------------------------------------------------------------------
    def on_blocked(self, msg):
        """Store a replan request (live hits in the map frame)."""
        if msg.header.frame_id not in ('map', ''):
            self.get_logger().error(
                f'blocked_obstacles must be in map, got '
                f'{msg.header.frame_id}', throttle_duration_sec=5.0)
            return
        self.dyn_pts = np.array(
            [(q.position.x, q.position.y) for q in msg.poses],
            dtype=float).reshape(-1, 2)
        self.dyn_t = self.get_clock().now()
        self.dyn_applied = False

    def apply_dynamic(self, x, y, now):
        """Stamp or expire the overlay on the planning grid before A*."""
        g = self.core.grid

        # Expire the overlay once dyn_hold passes without a new request.
        age = (None if self.dyn_t is None
               else (now - self.dyn_t).nanoseconds * 1e-9)
        live = age is not None and age <= self.get_parameter('dyn_hold').value
        if not live:
            if self.dyn_applied or g.dyn_flat:
                g.clear_dynamic()
                self.get_logger().info('Dynamic overlay cleared.')
            self.dyn_applied = False
            return
        if self.dyn_applied:
            return

        # Skip hits next to the car so the start cell stays free, then stamp.
        pts = self.dyn_pts
        far = np.hypot(pts[:, 0] - x, pts[:, 1] - y) > \
            self.get_parameter('dyn_exclude_r').value
        g.set_dynamic(pts[far], self.get_parameter('dyn_inflation').value)
        self.dyn_applied = True
        self.get_logger().info(
            f'Dynamic overlay stamped: {int(far.sum())} hits, '
            f'{len(g.dyn_flat)} cells.')

    # ------------------------------------------------------------------
    def lookup_xyyaw(self, target, source):
        """Latest transform as (x, y, yaw), or None if missing / stale."""
        try:
            tf = self.tf_buffer.lookup_transform(target, source, Time())
        except Exception as e:
            self.get_logger().warning(
                f'TF {target}->{source} unavailable: {e}',
                throttle_duration_sec=2.0)
            return None
        now = self.get_clock().now()
        age = (now - Time.from_msg(tf.header.stamp)).nanoseconds * 1e-9
        if age > self.tf_timeout and tf.header.stamp.sec != 0:
            self.get_logger().warning(
                f'TF {target}->{source} is stale ({age:.2f} s).',
                throttle_duration_sec=2.0)
            return None
        t = tf.transform.translation
        return t.x, t.y, yaw_from_quat(tf.transform.rotation)

    def check_reset(self):
        """A simulator reset re-initialises map->car_N/odom."""
        mo = self.lookup_xyyaw('map', self.odom_frame)
        if mo is None:
            return
        if self.map_odom is not None:
            dx = math.hypot(mo[0] - self.map_odom[0], mo[1] - self.map_odom[1])
            dyaw = abs(math.atan2(math.sin(mo[2] - self.map_odom[2]),
                                  math.cos(mo[2] - self.map_odom[2])))
            if dx > 0.2 or dyaw > 0.1:
                self.reset_count += 1
                self.core.reset()
                self.start_pose = None
                self.start_time = None
                self.finish_time = None
                self.executed = []
                self.dyn_pts = None
                self.dyn_t = None
                self.get_logger().warning(
                    f'Reset detected (map->odom moved {dx:.2f} m); '
                    f'lap progress and timing cleared.')
        self.map_odom = mo

    # ------------------------------------------------------------------
    def plan_once(self):
        if self.core.grid is None:
            self.publish_status('waiting_for_map')
            return
        self.check_reset()
        pose = self.lookup_xyyaw('map', self.base_frame)
        if pose is None:
            self.publish_status('no_pose', 'map->base_link TF unavailable')
            return
        x, y, yaw = pose
        now = self.get_clock().now()
        self.executed.append((x, y))

        if self.start_pose is None:
            self.start_pose = (x, y)
        elif self.start_time is None and \
                math.hypot(x - self.start_pose[0], y - self.start_pose[1]) > 0.3:
            self.start_time = now
            self.get_logger().info('Car started moving: lap timer started.')

        self.apply_dynamic(x, y, now)
        r = self.core.plan(x, y, yaw)
        self.last_result = r

        if r['reason'] == 'finished':
            if self.finish_time is None:
                self.finish_time = now
                self.get_logger().info(
                    f'LAP COMPLETE in {self.lap_time():.2f} s (sim time).')
            self.publish_path(np.zeros((0, 2)), now)
            self.publish_status('finished')
        elif r['ok']:
            self.last_ok_time = now
            self.publish_path(r['path'], now)
            self.publish_goal(r['goal'], now)
            self.publish_status('ok', r['reason'])
            info = r['smooth'] or {}
            self.get_logger().info(
                f'progress {100 * r["fraction"]:.1f}%  goal_idx '
                f'{r["goal_idx"]}  path {len(r["path"])} pts  A* '
                f'{r["astar_ms"]:.1f} ms  total {r["total_ms"]:.1f} ms  '
                f'max kappa {info.get("max_kappa", 0):.2f}  '
                f'car ({x:.1f},{y:.1f})  gap {r.get("start_gap", 0):.1f} m'
                f'{"  OFFTRACK" if self.core.progress.offtrack else ""}',
                throttle_duration_sec=2.0)
        else:
            # Do not republish an old path: the controller times out on a
            # stale path and stops, which is the deliberate fallback.
            self.get_logger().warning(f'Planning failed: {r["reason"]}',
                                      throttle_duration_sec=1.0)
            self.publish_status('plan_failed', r['reason'])

        if self.log_writer is not None:
            info = r.get('smooth') or {}
            self.log_writer.writerow([
                f'{now.nanoseconds * 1e-9:.3f}', f'{x:.3f}', f'{y:.3f}',
                f'{yaw:.3f}', f'{r.get("fraction", 0):.4f}', int(r['ok']),
                r['reason'], f'{r["astar_ms"]:.2f}', f'{r["total_ms"]:.2f}',
                r['expansions'],
                0 if r['path'] is None else len(r['path']),
                f'{info.get("max_kappa", 0):.3f}',
                int(info.get('feasible', False)), int(self.dyn_applied)])

    def lap_time(self):
        if self.start_time is None:
            return None
        end = self.finish_time or self.get_clock().now()
        return (end - self.start_time).nanoseconds * 1e-9

    # ------------------------------------------------------------------
    def publish_path(self, xy, now):
        msg = Path()
        msg.header.frame_id = 'map'
        msg.header.stamp = now.to_msg()
        n = len(xy)
        for i in range(n):
            j = min(i + 1, n - 1)
            k = max(j - 1, 0)
            yaw = math.atan2(xy[j, 1] - xy[k, 1], xy[j, 0] - xy[k, 0])
            ps = PoseStamped()
            ps.header = msg.header
            ps.pose.position.x = float(xy[i, 0])
            ps.pose.position.y = float(xy[i, 1])
            (ps.pose.orientation.x, ps.pose.orientation.y,
             ps.pose.orientation.z, ps.pose.orientation.w) = quat_from_yaw(yaw)
            msg.poses.append(ps)
        self.path_pub.publish(msg)

    def publish_goal(self, goal, now):
        ps = PoseStamped()
        ps.header.frame_id = 'map'
        ps.header.stamp = now.to_msg()
        ps.pose.position.x = float(goal[0])
        ps.pose.position.y = float(goal[1])
        ps.pose.orientation.w = 1.0
        self.goal_pub.publish(ps)

    def publish_status(self, state, reason=''):
        r = self.last_result or {}
        status = {
            'car_no': self.car_no,
            'state': state,
            'finished': self.finish_time is not None,
            'reason': reason,
            'progress': round(self.core.progress.fraction(), 4),
            'lap_time': self.lap_time(),
            'reset_count': self.reset_count,
            'plan_ms': round(r.get('total_ms', 0.0), 2),
            'dyn_overlay': self.dyn_applied,
        }
        self.status_pub.publish(String(data=json.dumps(status)))

    def publish_executed(self):
        if not self.executed:
            return
        msg = Path()
        msg.header.frame_id = 'map'
        msg.header.stamp = self.get_clock().now().to_msg()
        for x, y in self.executed:
            ps = PoseStamped()
            ps.header = msg.header
            ps.pose.position.x = x
            ps.pose.position.y = y
            ps.pose.orientation.w = 1.0
            msg.poses.append(ps)
        self.exec_pub.publish(msg)

    def destroy_node(self):
        if self.log_writer is not None:
            self._log_file.close()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = GlobalPlannerNode()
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
