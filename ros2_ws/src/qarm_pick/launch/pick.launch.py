"""
Full pick-and-place system for one perception x control combination.

    ros2 launch qarm_pick pick.launch.py perception:=A control:=pbvs
    ros2 launch qarm_pick pick.launch.py perception:=B control:=ibvs
    ros2 topic pub -1 /start_trigger std_msgs/msg/Empty {}

Arguments
  perception  A | B          (default A)
  control     pbvs | ibvs    (default pbvs)
  camera      true | false   start the RealSense node (false when replaying a bag)
  comm        true | false   start qarm_comm_node (needs windows/QArm_windows_server.py running)
  show        true | false   perception window
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def realsense(condition):
    rs_dir = get_package_share_directory('realsense2_camera')
    return IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(rs_dir, 'launch', 'rs_launch.py')),
        launch_arguments={
            'align_depth.enable': 'true',
            'pointcloud.enable': 'false',
            'rgb_camera.color_profile': '640x480x30',
            'depth_module.depth_profile': '640x480x30',
            'enable_sync': 'true',
            'log_level': 'warn',
        }.items(),
        condition=condition,
    )


def nodes(context):
    perception = LaunchConfiguration('perception').perform(context).upper()
    control = LaunchConfiguration('control').perform(context).lower()
    show = LaunchConfiguration('show').perform(context).lower() == 'true'
    if perception not in ('A', 'B'):
        raise RuntimeError('perception must be A or B')
    if control not in ('pbvs', 'ibvs'):
        raise RuntimeError('control must be pbvs or ibvs')
    params = os.path.join(get_package_share_directory('qarm_pick'), 'config', 'params.yaml')
    name = f'perception_{perception.lower()}'
    return [
        Node(package='qarm_pick', executable=name, name=name, output='screen',
             parameters=[params, {'show': show}]),
        Node(package='qarm_pick', executable='pick_manager', name='pick_manager', output='screen',
             parameters=[params, {'perception': perception, 'control': control}]),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('perception', default_value='A'),
        DeclareLaunchArgument('control', default_value='pbvs'),
        DeclareLaunchArgument('camera', default_value='true'),
        DeclareLaunchArgument('comm', default_value='true'),
        DeclareLaunchArgument('show', default_value='true'),
        realsense(IfCondition(LaunchConfiguration('camera'))),
        Node(package='qarm_core', executable='comm_node', name='qarm_comm_node', output='screen',
             condition=IfCondition(LaunchConfiguration('comm'))),
        OpaqueFunction(function=nodes),
    ])
