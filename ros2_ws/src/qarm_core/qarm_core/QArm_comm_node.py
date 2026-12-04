'''
TODO:
This node recieves the processed camera data (object coordinate)
Runs the numerical solver
sends the desired joint values through a port
'''

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray
from std_msgs.msg import String

import numpy as np
import socket
import json
from scipy.optimize import minimize

from .QArm_interface_scripts.kinematics import QArmUtilities # kinematic functions
from .QArm_interface_scripts.QArmSocketClient import QArmSocketClient # Socket functions

joint_bounds = [
    (-np.deg2rad(170), np.deg2rad(170)),  # q1 Base
    (-np.deg2rad(85),  np.deg2rad(85)),   # q2 Shoulder
    (-np.deg2rad(95),  np.deg2rad(75)),   # q3 Elbow
    (-np.deg2rad(160), np.deg2rad(160))   # q4 Wrist
]

class QArmClientNode(Node):
    
    def __init__(self):
        super().__init__("QArmClientNode")
        
        self.arm_client = QArmSocketClient()
        self.arm_client.connect()

        self.arm_commands_sub = self.create_subscription(
            Float64MultiArray,
            '/QArm_core_func/pos_cmds',
            self.send_command,
            10
        )

        self.gripper_commands_sub = self.create_subscription(
            String,
            '/QArm_core_func/gripper_cmds',
            self.send_grip_command,
            10
        )

        self.stream_arm_pos_pub = self.create_publisher(
            Float64MultiArray,
            '/QArm_core_func/read_pos',
            10
        )

        self.pos_read_update_freq = 30 # how often should we push an arm position update to the topic in Hz

        self.timer = self.create_timer(1.0/self.pos_read_update_freq, self.push_curr_phi)

    def push_curr_phi(self):
        msg = Float64MultiArray()
        msg.data = self.arm_client.latest_phi
        self.stream_arm_pos_pub.publish(msg)

    def send_command(self, msg):
        """Revieves list of joint angles to send to the QArm"""
        phi_command = list(msg.data[:4])
        self.arm_client.send_command(phi_command)
        #self.get_logger().info(f"Recieved and sent to windows server: {phi_command}")
    
    def send_grip_command(self, msg):
        """Recieves "open" or "close" to adjust the QArm gripper"""
        grip_cmd = msg.data
        self.arm_client.set_gripper(grip_cmd)
        self.get_logger().info(f"Recieved and sent gripper cmd: {grip_cmd}")

    def destroy_node(self):
        self.arm_client.close()
        super().destroy_node()

def main(args=None):
    rclpy.init(args=args)
    node = QArmClientNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == "__main__":
    main()
