"""AUTODROME driver launch.

    ros2 launch autodrome_driver_group_<N> drive.launch.py car_no:=1

Starts, for the selected car only:
  * global_planner  - occupancy-map A* to advancing centerline goals
  * pure_pursuit    - path tracking, speed control, supervision; the ONLY
                      publisher of /car_<car_no>/drive
  * local_planner   - sampled rollouts around the global path; avoids
                      the opponent and temporary obstacles
"""

import os
from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory

# The package name is the name of the share directory this file lives in,
# so the launch file keeps working if the group number changes.
PKG = Path(__file__).resolve().parents[1].name


def launch_setup(context, *args, **kwargs):
    car_no = int(LaunchConfiguration('car_no').perform(context))
    if car_no not in (1, 2):
        raise RuntimeError(f'car_no must be 1 or 2, got {car_no}')
    params_file = LaunchConfiguration('params_file').perform(context)
    log_dir = LaunchConfiguration('log_dir').perform(context)

    common = {'car_no': car_no, 'use_sim_time': True}
    nodes = [
        Node(package=PKG, executable='global_planner',
             name=f'global_planner_car{car_no}', output='screen',
             parameters=[params_file, common, {'log_dir': log_dir}]),
        Node(package=PKG, executable='pure_pursuit',
             name=f'pure_pursuit_car{car_no}', output='screen',
             parameters=[params_file, common]),
        # Local planner (teammate): subscribe to /car_N/global_path, scan,
        # odom; publish /car_N/local_path (nav_msgs/Path, frame 'map') and
        # optionally /car_N/speed_cap (std_msgs/Float32).
        Node(package=PKG, executable='local_planner',
             name=f'local_planner_car{car_no}', output='screen',
             parameters=[params_file, common]),
    ]
    return nodes


def generate_launch_description():
    default_params = os.path.join(
        get_package_share_directory(PKG), 'config', 'params.yaml')
    return LaunchDescription([
        DeclareLaunchArgument('car_no', default_value='1',
                              description='Car to control: 1 or 2'),
        DeclareLaunchArgument('params_file', default_value=default_params,
                              description='Parameter YAML file'),
        DeclareLaunchArgument('log_dir', default_value='',
                              description='If set, write planner CSV logs here'),
        OpaqueFunction(function=launch_setup),
    ])
