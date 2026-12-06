# autodrome_driver_group_9

AUTODROME autonomous racing driver (ROS 2 Humble, Python).
This package covers **global planning + pure-pursuit tracking**. The local
planner (teammate) plugs in through `/car_N/local_path` and `/car_N/speed_cap`.

## Dependencies
Ubuntu 22.04, ROS 2 Humble, plus:
```bash
sudo apt install ros-humble-ackermann-msgs python3-numpy python3-scipy
```

## Build (separate workspace, symlink to the submitted package)
```bash
mkdir -p ~/my_controller_ws/src
ln -s ~/AUTODROME_Driver/autodrome_driver_group_9 ~/my_controller_ws/src/
cd ~/my_controller_ws && colcon build --symlink-install
```

## Run
Terminal 1, the simulator (kit):
```bash
cd ~/AUTODROME_Driver && ./start_simulation.sh --domain 0
```
Terminal 2, the controller:
```bash
source /opt/ros/humble/setup.bash
source ~/AUTODROME_Driver/.runtime/install/setup.bash
source ~/my_controller_ws/install/setup.bash
export ROS_DOMAIN_ID=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
ros2 launch autodrome_driver_group_9 drive.launch.py car_no:=1
```
Launch arguments: `car_no` (1 or 2), `params_file` (default `config/params.yaml`),
`log_dir` (if set, the planner writes a CSV per run for the report).

## Architecture
```
/map ──► global_planner ──/car_N/global_path──► [local_planner] ──/car_N/local_path──► pure_pursuit ──► /car_N/drive
TF  ──►  (A* + smoothing, lap progress)                (teammate)   /car_N/speed_cap ──►  (tracking, speed, safety)
centerline.csv                                                        /car_N/scan, /car_N/odom, TF ──►
```
* **global_planner** (5 Hz, sim time): pose from TF `map→car_N/base_link`;
  monotonic progress on the centerline (windowed search, so a parallel part of
  the track is never chosen); goal 8 m ahead (shifted along the centerline if
  inside a block); 8-connected **A\*** on the map inflated by 0.40 m with a
  clearance cost (keeps the path away from walls); paths longer than
  1.6 × arc + 2 m are rejected (stops routes into dead ends or around the
  loop); **Laplacian smoothing** until curvature ≤ 0.9·tan(δmax)/L, with every
  point re-checked against the inflated map. Lap finished when progress passes
  the start index + 0.5 m. A simulator reset is detected from a jump in
  `map→car_N/odom`.
* **pure_pursuit** (30 Hz, wall clock): tracks the local path if fresh
  (< 0.5 s), otherwise the global path. Lookahead `Ld = 0.8 + 0.35·v`
  (≤ 3 m), `δ = atan(2 L sin α / Ld)`. Speed = min(v_max, curvature limit
  `sqrt(a_lat/κ)` with braking look-ahead, steering limit, cross-track slowdown,
  local-planner speed cap, LiDAR safety governor).
* **Supervision**: stops on stale odom (0.5 s), missing TF, no fresh path
  (2 s), or lap finished; caps to 1 m/s if LiDAR is stale; LiDAR `inf` values
  are ignored, never treated as obstacles.

## Topics
| Topic | Type | Dir |
|---|---|---|
| `/map` | OccupancyGrid | in |
| `/car_N/scan`, `/car_N/odom` | LaserScan, Odometry | in |
| `/car_N/vehicle_parameters` | String (JSON) | in |
| `/car_N/drive` | AckermannDriveStamped | **out (only publisher)** |
| `/car_N/global_path`, `/car_N/global_goal` | Path, PoseStamped | out |
| `/car_N/planner_status` | String (JSON: progress, lap_time, finished) | out |
| `/car_N/inflated_map`, `/car_N/executed_path` | OccupancyGrid, Path | out (RViz) |
| `/car_N/pp/lookahead`, `/car_N/pp/cross_track_error` | PointStamped, Float32 | out |
| `/car_N/local_path`, `/car_N/speed_cap` | Path (map), Float32 | in (from local planner) |

## Interface for the local planner
Subscribe to `/car_N/global_path`. Publish `/car_N/local_path` (frame `map`,
≥ 10 Hz) to steer around obstacles, and/or `/car_N/speed_cap` to slow/stop
(yield). Stop publishing and pure_pursuit falls back to the global path.
Do **not** publish `/car_N/drive` yourself.

## Things to measure in the real simulator
1. `ros2 topic echo /car_1/vehicle_parameters --once` → check `wheelbase`
   and where `base_link` is (set `base_to_rear_axle`, `front_from_base`).
2. Braking: drive at 4 m/s, command 0, record odom → actual deceleration.
   If it is close to 2 m/s², keep `v_max` ≈ 3–4 or set
   `cap_to_sensor_range: true`, since the 5 m LiDAR can't see far enough to stop faster.
3. Then raise `v_max` / `a_lat` step by step, logging laps with `log_dir`.

## Tests
```bash
cd ~/AUTODROME_Driver/autodrome_driver_group_9 && python3 -m pytest test
```
