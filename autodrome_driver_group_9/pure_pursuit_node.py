"""Pure-pursuit tracking + speed control + supervision for one car.

Path selection
  Tracks /car_N/local_path if it is fresh (teammate's local planner),
  otherwise /car_N/global_path. Both must be nav_msgs/Path in 'map'.
  /car_N/speed_cap (std_msgs/Float32, optional) lets the local planner
  slow down or stop the car (e.g. to yield) without its own drive publisher.

Supervision (all checked every control cycle, 50 Hz wall clock)
  * no / stale path            -> stop
  * stale odometry             -> stop
  * map->base_link TF missing  -> stop
  * stale LiDAR                -> slow to blind_speed
  * lap finished               -> stop and keep braking
  * LiDAR safety governor      -> cap speed to stop before obstacles in
                                  the swept corridor of the current arc

Publishes
  /car_N/drive                 ackermann_msgs/AckermannDriveStamped (only)
  /car_N/pp/lookahead          geometry_msgs/PointStamped (RViz)
  /car_N/pp/cross_track_error  std_msgs/Float32 (metres, + = left of path)
"""

import json
import math
import time

import numpy as np

import rclpy
from rclpy.clock import Clock, ClockType
from rclpy.node import Node
from rclpy.qos import (QoSProfile, ReliabilityPolicy, DurabilityPolicy,
                       qos_profile_sensor_data)
from rclpy.time import Time

from ackermann_msgs.msg import AckermannDriveStamped
from geometry_msgs.msg import PointStamped
from nav_msgs.msg import Odometry, Path
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Float32, String
from tf2_ros import Buffer, TransformListener

from .planning_utils import parse_vehicle_parameters
from .core import PurePursuitCore


SIM_MAX_STEER = 0.4189
SIM_MAX_SPEED = 20.0


def yaw_from_quat(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                      1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class PurePursuitNode(Node):

    def __init__(self):
        super().__init__('pure_pursuit')
        dp = self.declare_parameter
        dp('car_no', 1)
        dp('control_rate', 30.0)
        dp('path_timeout', 2.0)        # s (wall) since last global path
        dp('local_path_timeout', 0.5)  # s (wall) since last local path
        dp('odom_timeout', 0.5)
        dp('scan_timeout', 0.6)
        dp('speed_cap_timeout', 0.5)
        dp('tf_timeout', 0.5)          # s (sim) age of map->base_link
        dp('blind_speed', 1.0)         # speed cap without fresh LiDAR
        dp('use_vehicle_parameters', True)
        for k, v in PurePursuitCore.DEFAULTS.items():
            dp(k, v)

        gp = lambda n: self.get_parameter(n).value  # noqa: E731
        self.car_no = int(gp('car_no'))
        if self.car_no not in (1, 2):
            raise ValueError(f'car_no must be 1 or 2, got {self.car_no}')
        ns = f'/car_{self.car_no}'
        self.map_frame = 'map'
        self.base_frame = f'car_{self.car_no}/base_link'

        core_params = {k: gp(k) for k in PurePursuitCore.DEFAULTS}
        core_params['max_steer'] = min(float(core_params['max_steer']),
                                       SIM_MAX_STEER)
        core_params['v_max'] = min(float(core_params['v_max']), SIM_MAX_SPEED)
        self.core = PurePursuitCore(**core_params)
        self.use_vp = bool(gp('use_vehicle_parameters'))
        self.t = {k: float(gp(k)) for k in (
            'path_timeout', 'local_path_timeout', 'odom_timeout',
            'scan_timeout', 'speed_cap_timeout', 'tf_timeout',
            'blind_speed')}

        # Latest inputs (+ wall-clock receipt times).
        self.wall = Clock(clock_type=ClockType.STEADY_TIME)
        self.global_path = None
        self.global_path_t = None
        self.local_path = None
        self.local_path_t = None
        self.speed = 0.0
        self.odom_t = None
        self.obstacles = None
        self.scan_t = None
        self.lidar_tf = None          # (x, y, yaw) of lidar in base_link
        self.speed_cap = math.inf
        self.speed_cap_t = None
        self.finished = False
        self.last_reason = ''
        self.ctrl_ms = []

        latched = QoSProfile(depth=1,
                             reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(Path, f'{ns}/global_path',
                                 self.on_global_path, 1)
        self.create_subscription(Path, f'{ns}/local_path',
                                 self.on_local_path, 1)
        self.create_subscription(Odometry, f'{ns}/odom', self.on_odom,
                                 qos_profile_sensor_data)
        self.create_subscription(LaserScan, f'{ns}/scan', self.on_scan,
                                 qos_profile_sensor_data)
        self.create_subscription(Float32, f'{ns}/speed_cap',
                                 self.on_speed_cap, 1)
        self.create_subscription(String, f'{ns}/planner_status',
                                 self.on_status, latched)
        self.create_subscription(String, f'{ns}/vehicle_parameters',
                                 self.on_vehicle_params, latched)

        drive_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE)
        self.drive_pub = self.create_publisher(
            AckermannDriveStamped, f'{ns}/drive', drive_qos)
        self.la_pub = self.create_publisher(
            PointStamped, f'{ns}/pp/lookahead', 1)
        self.cte_pub = self.create_publisher(
            Float32, f'{ns}/pp/cross_track_error', 1)

        self.tf_buffer = Buffer()
        # Own thread: /tf traffic from both cars must not starve our callbacks.
        self.tf_listener = TransformListener(self.tf_buffer, self,
                                             spin_thread=True)

        # Control loop runs on the wall clock so commands keep flowing
        # (zero speed if inputs are stale) even if /clock stalls.
        period = 1.0 / float(gp('control_rate'))
        self.create_timer(period, self.control, clock=self.wall)
        self.create_timer(2.0, self.report, clock=self.wall)
        self.get_logger().info(
            f'Pure pursuit for car {self.car_no}: v_max '
            f'{self.core.p["v_max"]} m/s, steer limit '
            f'{self.core.p["max_steer"]} rad, wheelbase '
            f'{self.core.p["wheelbase"]} m. Publishing ONLY {ns}/drive.')

    # ------------------------------------------------------------------
    # Callbacks
    # ------------------------------------------------------------------
    def _now_wall(self):
        return self.wall.now().nanoseconds * 1e-9

    @staticmethod
    def _path_to_np(msg):
        if not msg.poses:
            return np.zeros((0, 2))
        return np.array([(p.pose.position.x, p.pose.position.y)
                         for p in msg.poses], dtype=float)

    def on_global_path(self, msg):
        if msg.header.frame_id not in ('map', ''):
            self.get_logger().error(
                f'global_path must be in map, got {msg.header.frame_id}',
                throttle_duration_sec=5.0)
            return
        xy = self._path_to_np(msg)
        if len(xy) == 0 and self.finished:
            return   # keep the last path to steer on while braking
        self.global_path = xy
        self.global_path_t = self._now_wall()

    def on_local_path(self, msg):
        if msg.header.frame_id not in ('map', ''):
            self.get_logger().error(
                f'local_path must be in map, got {msg.header.frame_id}',
                throttle_duration_sec=5.0)
            return
        self.local_path = self._path_to_np(msg)
        self.local_path_t = self._now_wall()

    def on_odom(self, msg):
        # Body-frame forward speed (twist is in car_N/base_link).
        self.speed = float(msg.twist.twist.linear.x)
        self.odom_t = self._now_wall()

    def on_speed_cap(self, msg):
        v = float(msg.data)
        if math.isfinite(v):
            self.speed_cap = max(0.0, v)
            self.speed_cap_t = self._now_wall()

    def on_status(self, msg):
        try:
            st = json.loads(msg.data)
        except ValueError:
            return
        was = self.finished
        self.finished = bool(st.get('finished', False))
        if self.finished and not was:
            self.get_logger().info(
                f'Lap finished (lap time {st.get("lap_time")} s); stopping.')

    def on_vehicle_params(self, msg):
        if not self.use_vp:
            return
        try:
            vp = parse_vehicle_parameters(msg.data)
        except Exception as e:
            self.get_logger().warning(f'Could not parse vehicle params: {e}')
            return
        if 'wheelbase' in vp:
            self.core.p['wheelbase'] = vp['wheelbase']
        if 'max_steer' in vp:
            self.core.p['max_steer'] = min(self.core.p['max_steer'],
                                           vp['max_steer'])
        self.get_logger().info(f'Vehicle parameters applied: {vp}')

    def on_scan(self, msg):
        if self.lidar_tf is None:
            try:
                tf = self.tf_buffer.lookup_transform(
                    self.base_frame, msg.header.frame_id, Time())
                t = tf.transform.translation
                self.lidar_tf = (t.x, t.y, yaw_from_quat(tf.transform.rotation))
                self.get_logger().info(
                    f'{msg.header.frame_id} in base_link: '
                    f'({t.x:.3f}, {t.y:.3f}, yaw {self.lidar_tf[2]:.3f})')
            except Exception as e:
                self.get_logger().warning(
                    f'LiDAR TF unavailable: {e}', throttle_duration_sec=2.0)
                return
        r = np.asarray(msg.ranges, dtype=float)
        ang = msg.angle_min + msg.angle_increment * np.arange(len(r))
        # Only finite returns inside the valid band are obstacles;
        # +inf means "nothing within 5 m", never an obstacle at 5 m.
        ok = np.isfinite(r) & (r >= msg.range_min) & (r <= msg.range_max)
        r = r[ok]
        ang = ang[ok]
        lx, ly, lyaw = self.lidar_tf
        a = ang + lyaw
        self.obstacles = (lx + r * np.cos(a), ly + r * np.sin(a))
        self.scan_t = self._now_wall()

    # ------------------------------------------------------------------
    # Control loop
    # ------------------------------------------------------------------
    def _fresh(self, t, timeout):
        return t is not None and (self._now_wall() - t) <= timeout

    def get_pose(self):
        try:
            tf = self.tf_buffer.lookup_transform(
                self.map_frame, self.base_frame, Time())
        except Exception:
            return None
        age = (self.get_clock().now()
               - Time.from_msg(tf.header.stamp)).nanoseconds * 1e-9
        if age > self.t['tf_timeout'] and tf.header.stamp.sec != 0:
            return None
        t = tf.transform.translation
        return t.x, t.y, yaw_from_quat(tf.transform.rotation)

    def publish_drive(self, speed, steer):
        if not (math.isfinite(speed) and math.isfinite(steer)):
            speed, steer = 0.0, 0.0
        msg = AckermannDriveStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.base_frame
        msg.drive.speed = float(min(max(speed, 0.0), SIM_MAX_SPEED))
        msg.drive.steering_angle = float(
            min(max(steer, -SIM_MAX_STEER), SIM_MAX_STEER))
        # steering_angle_velocity / acceleration / jerk stay 0 (required).
        self.drive_pub.publish(msg)

    def stop(self, reason):
        if reason != self.last_reason:
            self.get_logger().warning(f'STOP: {reason}')
        self.last_reason = reason
        self.publish_drive(0.0, 0.0)

    def control(self):
        t0 = time.perf_counter()
        if self.finished:
            # Brake, but keep steering along the last path: stopping with
            # the wheels straight can run the car into a wall in a corner.
            steer = 0.0
            pose = self.get_pose()
            path = self.global_path if self.global_path is not None \
                and len(self.global_path) >= 2 else self.local_path
            if pose is not None and path is not None and len(path) >= 2:
                _, steer, _ = self.core.compute(*pose, self.speed, path)
            if self.last_reason != 'lap finished':
                self.get_logger().warning('STOP: lap finished')
            self.last_reason = 'lap finished'
            return self.publish_drive(0.0, steer)
        if not self._fresh(self.odom_t, self.t['odom_timeout']):
            return self.stop('odometry missing or stale')
        pose = self.get_pose()
        if pose is None:
            return self.stop('map->base_link transform unavailable')

        if self._fresh(self.local_path_t, self.t['local_path_timeout']) \
                and self.local_path is not None and len(self.local_path) >= 2:
            path, src = self.local_path, 'local'
        elif self._fresh(self.global_path_t, self.t['path_timeout']) \
                and self.global_path is not None \
                and len(self.global_path) >= 2:
            path, src = self.global_path, 'global'
        else:
            return self.stop('no fresh path')

        scan_ok = self._fresh(self.scan_t, self.t['scan_timeout'])
        x, y, yaw = pose
        speed, steer, dbg = self.core.compute(
            x, y, yaw, self.speed, path, self.obstacles if scan_ok else None)

        reason = dbg.get('reason', f'tracking {src} path')
        if not scan_ok and speed > self.t['blind_speed']:
            speed = self.t['blind_speed']
            reason = 'LiDAR stale: blind speed'
        if self._fresh(self.speed_cap_t, self.t['speed_cap_timeout']) \
                and self.speed_cap < speed:
            speed = self.speed_cap
            reason = 'local planner speed cap'
        if reason != self.last_reason:
            self.get_logger().info(f'mode: {reason}')
        self.last_reason = reason
        self.publish_drive(speed, steer)

        if 'target' in dbg:
            pt = PointStamped()
            pt.header.frame_id = 'map'
            pt.header.stamp = self.get_clock().now().to_msg()
            pt.point.x, pt.point.y = dbg['target']
            self.la_pub.publish(pt)
        if 'cte' in dbg:
            self.cte_pub.publish(Float32(data=float(dbg['cte'])))
        self.ctrl_ms.append((time.perf_counter() - t0) * 1000.0)

    def report(self):
        if self.ctrl_ms:
            a = np.array(self.ctrl_ms)
            self.get_logger().info(
                f'control loop {a.mean():.2f} ms mean / {a.max():.2f} ms max '
                f'over {len(a)} cycles; v={self.speed:.2f} m/s; '
                f'mode: {self.last_reason}')
            self.ctrl_ms = []

    def destroy_node(self):
        # Leave the car braking rather than holding the last command.
        try:
            self.publish_drive(0.0, 0.0)
        except Exception:
            pass
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = PurePursuitNode()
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
