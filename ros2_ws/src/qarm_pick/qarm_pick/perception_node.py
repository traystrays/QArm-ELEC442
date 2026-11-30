"""
Perception node, method A (Lab 3: colour + one depth value) or B (colour + point cloud).

Run as `perception_a` or `perception_b` (same code, method preset), or set the `method`
parameter.

Subscribes
  /camera/camera/color/image_raw                   sensor_msgs/Image (bgr8)
  /camera/camera/aligned_depth_to_color/image_raw  sensor_msgs/Image (16UC1, mm)
  /camera/camera/color/camera_info                 sensor_msgs/CameraInfo
  /QArm_core_func/read_pos                         std_msgs/Float64MultiArray (joint angles)
Publishes
  /target/cam    geometry_msgs/PointStamped  object point in the camera frame (only when depth is valid)
  /target/base   geometry_msgs/PointStamped  the same point in the base frame (for logging/RViz)
  /target/info   std_msgs/Float64MultiArray  INFO_FIELDS below, one message per detection
  /target/label  std_msgs/String             colour name of the detected object
"""
import os
import time
from collections import deque

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import PointStamped
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Float64MultiArray, String

from .tools.hand_eye import HandEye
from .tools.vision import estimate_a, estimate_b, temporal_median

# Layout of /target/info (Float64MultiArray.data)
INFO_FIELDS = ['u', 'v', 'area', 'Z', 'yaw', 'height', 'table_z',
               'px', 'py', 'pz', 'phi1', 'phi2', 'phi3', 'phi4', 'valid']


def default_config_path(name):
    """config/<name> in the installed share directory, or next to the sources."""
    try:
        from ament_index_python.packages import get_package_share_directory
        p = os.path.join(get_package_share_directory('qarm_pick'), 'config', name)
        if os.path.exists(p):
            return p
    except Exception:
        pass
    return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'config', name)


def parse_colors(names, lowers, uppers):
    """{'green': [(lo, hi)], 'red': [(lo1, hi1), (lo2, hi2)]} from flat 3*k lists."""
    out = {}
    for name in names:
        lo, hi = list(lowers[name]), list(uppers[name])
        if len(lo) != len(hi) or len(lo) % 3:
            raise ValueError(f'colour {name}: lower/upper must be the same length, a multiple of 3')
        out[name] = [(lo[i:i + 3], hi[i:i + 3]) for i in range(0, len(lo), 3)]
    return out


class PerceptionNode(Node):
    def __init__(self, method=None):
        super().__init__('perception_' + (method or 'node').lower())
        p = self.declare_parameter
        self.method = (method or p('method', 'A').value).upper()
        if self.method not in ('A', 'B'):
            raise ValueError("method must be 'A' or 'B'")
        hand_eye_file = p('hand_eye_file', '').value or default_config_path('hand_eye.npz')
        names = list(p('colors', ['green']).value)
        lowers, uppers = {}, {}
        for n in names:
            lowers[n] = p(f'{n}_lower', [35, 100, 100]).value
            uppers[n] = p(f'{n}_upper', [85, 255, 255]).value
        self.colors = parse_colors(names, lowers, uppers)
        self.z_min = p('z_min', 0.4).value
        self.z_max = p('z_max', 1.0).value
        self.min_area = p('min_area', 400).value
        self.object_radius = p('object_radius', 0.02).value
        self.table_z = p('table_z', -0.011).value
        self.temporal_frames = p('temporal_frames', 3).value        # B only, while the arm is still
        self.show = p('show', True).value

        self.he = HandEye.from_file(hand_eye_file)
        self.get_logger().info(f'Perception {self.method}; hand-eye from {hand_eye_file}; colours {names}')

        self.bridge = CvBridge()
        self.K = None
        self.depth = deque(maxlen=max(1, self.temporal_frames))
        self.joints = deque(maxlen=30)                                 # (time, phi)
        self.clock = time.monotonic                                    # replaceable (tests)

        self.create_subscription(Image, '/camera/camera/color/image_raw', self.on_color, 5)
        self.create_subscription(Image, '/camera/camera/aligned_depth_to_color/image_raw', self.on_depth, 5)
        self.create_subscription(CameraInfo, '/camera/camera/color/camera_info', self.on_info, 5)
        self.create_subscription(Float64MultiArray, '/QArm_core_func/read_pos', self.on_joints, 10)
        self.pub_cam = self.create_publisher(PointStamped, '/target/cam', 10)
        self.pub_base = self.create_publisher(PointStamped, '/target/base', 10)
        self.pub_info = self.create_publisher(Float64MultiArray, '/target/info', 10)
        self.pub_label = self.create_publisher(String, '/target/label', 10)

    # ------------------------------------------------------------ callbacks
    def on_info(self, msg):
        self.K = np.array(msg.k, dtype=float).reshape(3, 3)

    def on_joints(self, msg):
        if len(msg.data) >= 4:
            self.joints.append((self.clock(), np.array(msg.data[:4], dtype=float)))

    def on_depth(self, msg):
        self.depth.append(self.bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough'))

    def arm_still(self, window=0.3, tol=0.002):
        now = self.clock()
        recent = [q for t, q in self.joints if now - t <= window]
        if len(recent) < 3:
            return False
        arr = np.array(recent)
        return bool(np.max(arr.max(axis=0) - arr.min(axis=0)) < tol)

    def on_color(self, msg):
        if self.K is None or not self.depth:
            return
        phi = self.joints[-1][1] if self.joints else None
        if self.method == 'B' and phi is None:
            self.get_logger().warn('Perception B needs /QArm_core_func/read_pos', throttle_duration_sec=2.0)
            return
        bgr = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        depth = self.depth[-1]
        if depth.shape[:2] != bgr.shape[:2]:
            self.get_logger().warn('Depth and colour sizes differ: enable align_depth', throttle_duration_sec=2.0)
            return
        det, label = self.detect(bgr, depth, phi)
        if det is not None:
            self.publish(det, label, msg.header.stamp, phi)
        if self.show:
            self.draw(bgr, det, label)

    # ------------------------------------------------------------ processing
    def detect(self, bgr, depth, phi):
        """Run the method for every colour; keep the colour with the largest blob."""
        if self.method == 'B' and len(self.depth) > 1 and self.arm_still():
            depth = temporal_median(list(self.depth))
        best, best_label = None, None
        for name, ranges in self.colors.items():
            if self.method == 'A':
                det = estimate_a(bgr, depth, self.K, ranges, self.z_min, self.z_max, self.min_area)
            else:
                det = estimate_b(bgr, depth, self.K, self.he.camera_pose(phi), ranges, self.z_min,
                                 self.z_max, self.min_area, table_z_default=self.table_z,
                                 object_radius=self.object_radius)
            if det is not None and (best is None or det.area > best.area):
                best, best_label = det, name
        return best, best_label

    def publish(self, det, label, stamp, phi):
        valid = det.p_cam is not None
        p = det.p_cam if valid else np.full(3, np.nan)
        q = phi if phi is not None else np.full(4, np.nan)
        info = Float64MultiArray()
        info.data = det.info_array() + [float(v) for v in p] + [float(v) for v in q] + [1.0 if valid else 0.0]
        self.pub_label.publish(String(data=label))
        self.pub_info.publish(info)
        if not valid:
            return
        m = PointStamped()
        m.header.stamp = stamp
        m.header.frame_id = 'cam'
        m.point.x, m.point.y, m.point.z = (float(v) for v in p)
        self.pub_cam.publish(m)
        if phi is not None:
            b = self.he.cam_to_base(p, phi)
            mb = PointStamped()
            mb.header.stamp = stamp
            mb.header.frame_id = 'base'
            mb.point.x, mb.point.y, mb.point.z = (float(v) for v in b)
            self.pub_base.publish(mb)

    def draw(self, bgr, det, label):
        img = bgr.copy()
        if det is not None:
            u, v = int(round(det.u)), int(round(det.v))
            cv2.circle(img, (u, v), 6, (0, 0, 255), -1)
            z = f'{det.Z:.3f} m' if np.isfinite(det.Z) else 'no depth'
            txt = f'{self.method} {label} {z}'
            if np.isfinite(det.yaw):
                txt += f' yaw {np.degrees(det.yaw):.0f} deg'
            cv2.putText(img, txt, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.imshow(f'perception {self.method}', img)
        cv2.waitKey(1)


def main(args=None, method=None):
    rclpy.init(args=args)
    node = PerceptionNode(method)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def main_a(args=None):
    main(args, 'A')


def main_b(args=None):
    main(args, 'B')


if __name__ == '__main__':
    main()
