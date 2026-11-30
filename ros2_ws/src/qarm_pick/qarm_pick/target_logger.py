"""
Logs perception output for the offline A vs B comparison (plan Step 5).

perception_test.launch.py runs perception A and B side by side on the same frames
(live, or from a ros2 bag), with their topics remapped to /target_a/... and /target_b/...
This node writes one CSV row per detection, with the object's ground truth that you set
as parameters (the taped grid position and the object's centre height).

    ros2 run qarm_pick target_logger --ros-args -p tag:=pos3 -p gt:=[0.45,0.10,0.019]

Output: <data_dir>/perception_log.csv, analysed by scripts/analyze_perception.py
"""
import csv
import os
import time

import numpy as np
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray

from .perception_node import INFO_FIELDS, default_config_path
from .tools.hand_eye import HandEye

FIELDS = ['time', 'tag', 'method', 'valid', 'u', 'v', 'area', 'Z', 'est_x', 'est_y', 'est_z',
          'gt_x', 'gt_y', 'gt_z', 'yaw_deg', 'height', 'table_z']


class TargetLogger(Node):
    def __init__(self):
        super().__init__('target_logger')
        p = self.declare_parameter
        self.tag = p('tag', 'run').value
        self.gt = [float(v) for v in p('gt', [float('nan')] * 3).value]
        data_dir = os.path.expanduser(p('data_dir', '/workspaces/CV_lab/data').value)
        he_file = p('hand_eye_file', '').value or default_config_path('hand_eye.npz')
        self.he = HandEye.from_file(he_file)
        os.makedirs(data_dir, exist_ok=True)
        self.path = os.path.join(data_dir, 'perception_log.csv')
        new = not os.path.exists(self.path)
        self.f = open(self.path, 'a', newline='', encoding='utf-8')
        self.w = csv.writer(self.f)
        if new:
            self.w.writerow(FIELDS)
        self.counts = {'A': [0, 0], 'B': [0, 0]}
        self.create_subscription(Float64MultiArray, '/target_a/info', lambda m: self.on_info('A', m), 20)
        self.create_subscription(Float64MultiArray, '/target_b/info', lambda m: self.on_info('B', m), 20)
        self.create_timer(5.0, self.report)
        self.get_logger().info(f'Logging tag={self.tag} gt={self.gt} to {self.path}')

    def on_info(self, method, msg):
        if len(msg.data) != len(INFO_FIELDS):
            return
        f = dict(zip(INFO_FIELDS, msg.data))
        valid = f['valid'] > 0.5
        est = [float('nan')] * 3
        phi = np.array([f['phi1'], f['phi2'], f['phi3'], f['phi4']])
        if valid and np.all(np.isfinite(phi)):
            est = list(self.he.cam_to_base([f['px'], f['py'], f['pz']], phi))
        self.counts[method][0] += 1
        self.counts[method][1] += int(valid)
        self.w.writerow([f'{time.time():.3f}', self.tag, method, int(valid), f"{f['u']:.1f}", f"{f['v']:.1f}",
                         f"{f['area']:.0f}", f"{f['Z']:.4f}", *[f'{v:.4f}' for v in est], *self.gt,
                         f"{np.degrees(f['yaw']):.1f}" if np.isfinite(f['yaw']) else '',
                         f"{f['height']:.4f}" if np.isfinite(f['height']) else '',
                         f"{f['table_z']:.4f}" if np.isfinite(f['table_z']) else ''])

    def report(self):
        self.f.flush()
        a, b = self.counts['A'], self.counts['B']
        self.get_logger().info(f'logged A {a[1]}/{a[0]} valid, B {b[1]}/{b[0]} valid')

    def destroy_node(self):
        self.f.close()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = TargetLogger()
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
