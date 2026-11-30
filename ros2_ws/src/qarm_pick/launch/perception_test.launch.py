"""
Perception A and B side by side on the same frames, plus the logger (plan Step 5).
The arm does not move.

Live (camera + arm server running):
    ros2 launch qarm_pick perception_test.launch.py tag:=pos3 gt:='[0.45, 0.10, 0.019]'
    ros2 topic pub -1 /pick/park std_msgs/msg/Empty {}       # arm to the survey pose, then record

Recorded (replay a bag that contains colour, aligned depth, camera_info and read_pos):
    ros2 launch qarm_pick perception_test.launch.py camera:=false comm:=false tag:=pos3 gt:='[0.45, 0.10, 0.019]'
    ros2 bag play <bag folder>

Results: <data_dir>/perception_log.csv -> python3 scripts/analyze_perception.py
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def nodes(context):
    params = os.path.join(get_package_share_directory('qarm_pick'), 'config', 'params.yaml')
    tag = LaunchConfiguration('tag').perform(context)
    gt = [float(v) for v in LaunchConfiguration('gt').perform(context).strip('[] ').split(',')]
    if len(gt) != 3:
        raise RuntimeError("gt must be three numbers, e.g. gt:='[0.45, 0.10, 0.019]'")
    out = []
    for m in ('a', 'b'):
        out.append(Node(
            package='qarm_pick', executable=f'perception_{m}', name=f'perception_{m}', output='screen',
            parameters=[params, {'show': LaunchConfiguration('show').perform(context).lower() == 'true'}],
            remappings=[('/target/info', f'/target_{m}/info'), ('/target/cam', f'/target_{m}/cam'),
                        ('/target/base', f'/target_{m}/base'), ('/target/label', f'/target_{m}/label')]))
    out.append(Node(package='qarm_pick', executable='target_logger', name='target_logger', output='screen',
                    parameters=[params, {'tag': tag, 'gt': gt}]))
    if LaunchConfiguration('comm').perform(context).lower() == 'true':
        # Only to park the arm at the survey pose: ros2 topic pub -1 /pick/park std_msgs/msg/Empty {}
        out.append(Node(package='qarm_pick', executable='pick_manager', name='pick_manager', output='screen',
                        parameters=[params]))
    return out


def generate_launch_description():
    rs_dir = get_package_share_directory('realsense2_camera')
    return LaunchDescription([
        DeclareLaunchArgument('camera', default_value='true'),
        DeclareLaunchArgument('comm', default_value='true'),
        DeclareLaunchArgument('show', default_value='true'),
        DeclareLaunchArgument('tag', default_value='run'),
        DeclareLaunchArgument('gt', default_value='[nan, nan, nan]'),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(rs_dir, 'launch', 'rs_launch.py')),
            launch_arguments={'align_depth.enable': 'true', 'rgb_camera.color_profile': '640x480x30',
                              'depth_module.depth_profile': '640x480x30', 'enable_sync': 'true',
                              'log_level': 'warn'}.items(),
            condition=IfCondition(LaunchConfiguration('camera'))),
        Node(package='qarm_core', executable='comm_node', name='qarm_comm_node', output='screen',
             condition=IfCondition(LaunchConfiguration('comm'))),
        OpaqueFunction(function=nodes),
    ])
