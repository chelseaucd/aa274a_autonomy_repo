#!/usr/bin/env python3
"""Frontier exploration that stops for 5 s at stop signs (Section 7, Task 4).

  ros2 launch autonomy_repo frontier_exploration_stop.launch.py                          # sim, hold_pose
  ros2 launch autonomy_repo frontier_exploration_stop.launch.py stop_method:=pause_topic # other stop method
  ros2 launch autonomy_repo frontier_exploration_stop.launch.py use_sim_time:=false      # real robot

On the robot the detector runs from: ros2 launch asl_tb3_driver bringup.launch.py camera:=true
In simulation, fake a detection with:
  ros2 topic pub --once /detector_bool std_msgs/msg/Bool "{data: true}"
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    use_sim_time = LaunchConfiguration("use_sim_time")
    clock = {"use_sim_time": ParameterValue(use_sim_time, value_type=bool)}
    stop_params = {
        "stop_method": ParameterValue(LaunchConfiguration("stop_method"), value_type=str),
        "stop_duration": ParameterValue(LaunchConfiguration("stop_duration"), value_type=float),
        "ignore_duration": ParameterValue(LaunchConfiguration("ignore_duration"), value_type=float),
    }
    return LaunchDescription([
        DeclareLaunchArgument("use_sim_time", default_value="true"),
        DeclareLaunchArgument("stop_method", default_value="hold_pose",
                              description="hold_pose or pause_topic"),
        DeclareLaunchArgument("stop_duration", default_value="5.0"),
        DeclareLaunchArgument("ignore_duration", default_value="3.0"),
        # RViz to visualize the map being built in real time
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(PathJoinSubstitution([
                FindPackageShare("asl_tb3_sim"), "launch", "rviz.launch.py",
            ])),
            launch_arguments={
                "config": PathJoinSubstitution([
                    FindPackageShare("autonomy_repo"), "rviz", "default.rviz",
                ]),
                "use_sim_time": use_sim_time,
            }.items(),
        ),
        Node(package="asl_tb3_lib", executable="state_publisher.py",
             parameters=[clock], output="screen"),
        Node(package="autonomy_repo", executable="navigator.py",
             parameters=[clock], output="screen"),
        # delay the exploration node so the map, state and navigator are up first
        TimerAction(period=5.0, actions=[
            Node(package="autonomy_repo", executable="frontier_explorer_stop.py",
                 parameters=[clock, stop_params], output="screen"),
        ]),
    ])
