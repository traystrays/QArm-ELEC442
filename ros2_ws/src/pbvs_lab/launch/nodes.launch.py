import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node

def generate_launch_description():

    # Path to the official realsense2_camera launch file
    realsense_launch_dir = get_package_share_directory('realsense2_camera')
    realsense_launch_file = os.path.join(realsense_launch_dir, 'launch', 'rs_launch.py')

    # Include RealSense launch file with parameters
    realsense_node = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(realsense_launch_file),
        launch_arguments={
            'align_depth.enable': 'true',
            'pointcloud.enable': 'true',
            # Corrected parameter names:
            'rgb_camera.color_profile': '640x480x30',
            'depth_module.depth_profile': '640x480x30',
            'enable_sync': 'true',
            'log_level': 'info'
        }.items()
    )

    image_processor = Node(
        package='pbvs_lab',
        executable='img_pr',
        name='image_process_node',
        output='screen',
    )

    state_machine = Node(
        package = 'pbvs_lab',
        executable = 'state_mac',
        name = 'state_machine_node',
        output = 'screen'
    )

    qarm_comm_node = Node(
        package = 'qarm_core',
        executable = 'comm_node',
        name = 'qarm_comm_node',
        output = 'screen'
    )

    return LaunchDescription([
        realsense_node,
        qarm_comm_node,
        image_processor,
        state_machine
    ])