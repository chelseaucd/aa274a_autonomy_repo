#!/usr/bin/env python3
"""Frontier exploration: RViz, state publisher, navigator, and the exploration node."""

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
    return LaunchDescription([
        # set use_sim_time:=false on the real TurtleBot
        DeclareLaunchArgument("use_sim_time", default_value="true"),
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
            Node(package="autonomy_repo", executable="frontier_explorer.py",
                 parameters=[clock], output="screen"),
        ]),
    ])
