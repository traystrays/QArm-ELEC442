"""
Complete IBVS closed-loop pick-and-place (setup guide 5.3). Wraps qarm_pick/pick.launch.py with control:=ibvs.

    ros2 launch ibvs_lab ibvs_demo.launch.py                    # perception A (Lab 3 method)
    ros2 launch ibvs_lab ibvs_demo.launch.py perception:=B
    ros2 topic pub -1 /start_trigger std_msgs/msg/Empty {}   # in another terminal, starts one pick

Needs windows/QArm_windows_server.py running on the Windows side.
Arguments passed through: perception, camera, comm, show.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration

ARGS = {'perception': 'A', 'camera': 'true', 'comm': 'true', 'show': 'true'}


def generate_launch_description():
    inner = os.path.join(get_package_share_directory('qarm_pick'), 'launch', 'pick.launch.py')
    passed = {k: LaunchConfiguration(k) for k in ARGS}
    passed['control'] = 'ibvs'
    return LaunchDescription(
        [DeclareLaunchArgument(k, default_value=v) for k, v in ARGS.items()]
        + [IncludeLaunchDescription(PythonLaunchDescriptionSource(inner), launch_arguments=passed.items())])
