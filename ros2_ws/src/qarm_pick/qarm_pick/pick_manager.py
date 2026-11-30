"""
Pick manager: the PBVS or IBVS controller and the pick-and-place state machine.

All logic lives in tools/pick_core.py (tested in simulation); this node only connects it
to ROS.

Subscribes
  /QArm_core_func/read_pos            std_msgs/Float64MultiArray  joint angles (from qarm_comm_node)
  /target/info                        std_msgs/Float64MultiArray  detections (from perception_a / perception_b)
  /target/label                       std_msgs/String             colour of the detection (selects the bin)
  /camera/camera/color/camera_info    sensor_msgs/CameraInfo      fx for the IBVS pixel tolerance
  /start_trigger                      std_msgs/Empty              start one pick
  /pick/teach                         geometry_msgs/Point         teach the IBVS goal: true grasp point (m, base frame)
  /pick/park                          std_msgs/Empty              move to the survey pose and stay (perception test)
Publishes
  /QArm_core_func/pos_cmds            std_msgs/Float64MultiArray  joint commands
  /QArm_core_func/gripper_cmds        std_msgs/String             'open' / 'close'
  /pick/state                         std_msgs/String             current state
Files (in data_dir)
  trials.csv                          one row per pick; fill in success / grasp_error_mm by hand
  ibvs_goal_A.npz, ibvs_goal_B.npz    taught IBVS goals
"""
import csv
import os
import time

import numpy as np
import rclpy
from geometry_msgs.msg import Point
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo
from std_msgs.msg import Empty, Float64MultiArray, String

from .perception_node import INFO_FIELDS, default_config_path
from .tools.hand_eye import HandEye
from .tools.pick_core import PickConfig, PickCore
from .tools.vision import Detection

TRIAL_FIELDS = ['trial_id', 'date', 'control', 'perception', 'label', 'result', 'duration_s',
                'survey_x', 'survey_y', 'survey_z', 'grasp_x', 'grasp_y', 'grasp_z',
                'tip_x', 'tip_y', 'tip_z', 'wrist_deg', 'hand_eye_file', 'ibvs_goal',
                'success', 'grasp_error_mm', 'notes']


def info_to_detection(data):
    """Inverse of perception_node.publish: Float64MultiArray.data -> (Detection, phi)."""
    if len(data) != len(INFO_FIELDS):
        return None, None
    f = dict(zip(INFO_FIELDS, data))
    p = np.array([f['px'], f['py'], f['pz']])
    det = Detection(f['u'], f['v'], f['area'], f['Z'],
                    p_cam=p if f['valid'] > 0.5 and np.all(np.isfinite(p)) else None,
                    yaw=f['yaw'], height=f['height'], table_z=f['table_z'])
    phi = np.array([f['phi1'], f['phi2'], f['phi3'], f['phi4']])
    return det, (phi if np.all(np.isfinite(phi)) else None)


def save_goal(path, goal, perception, standoff):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    # goal: features (x, y, Z) of the object when it is `standoff` m along the gripper axis
    with open(path, 'wb') as f:                  # open() so numpy does not append another .npz
        np.savez(f, goal=np.asarray(goal, dtype=float).reshape(3), standoff=np.array(float(standoff)),
                 perception=np.array(str(perception)), date=np.array(time.strftime('%Y-%m-%d %H:%M')))


def load_goal(path, standoff):
    with np.load(path, allow_pickle=False) as d:
        taught = float(d['standoff']) if 'standoff' in d.files else standoff
        goal = np.array(d['goal'], dtype=float).reshape(3)
    if abs(taught - standoff) > 1e-6:
        raise ValueError(f'{path} was taught with standoff {taught}, but standoff is now {standoff}')
    return goal


class PickManager(Node):
    def __init__(self):
        super().__init__('pick_manager')
        p = self.declare_parameter
        cfg = PickConfig()
        cfg.control = p('control', 'pbvs').value.lower()
        cfg.perception = p('perception', 'A').value.upper()
        if cfg.control not in ('pbvs', 'ibvs') or cfg.perception not in ('A', 'B'):
            raise ValueError("control must be pbvs|ibvs and perception A|B")
        cfg.survey_pose = tuple(p('survey_pose', list(cfg.survey_pose)).value)
        cfg.standoff = p('standoff', cfg.standoff).value
        cfg.lock_cam_dist = p('lock_cam_dist', cfg.lock_cam_dist).value
        cfg.object_radius = p('object_radius', cfg.object_radius).value
        cfg.floor_z = p('floor_z', cfg.floor_z).value
        cfg.joint_speed = p('joint_speed', cfg.joint_speed).value
        cfg.line_speed = p('line_speed', cfg.line_speed).value
        cfg.approach_speed = p('approach_speed', cfg.approach_speed).value
        cfg.lift = p('lift', cfg.lift).value
        cfg.jaw_axis = p('jaw_axis', cfg.jaw_axis).value
        cfg.use_yaw = p('use_yaw', cfg.use_yaw).value
        cfg.ibvs_gain = p('ibvs_gain', cfg.ibvs_gain).value
        cfg.ibvs_qdot_max = p('ibvs_qdot_max', cfg.ibvs_qdot_max).value
        rate = p('rate_hz', 30.0).value
        cfg.dt = 1.0 / rate
        bin_names = list(p('bin_names', ['default']).value)
        bins = {}
        for n in bin_names:
            xyz = p(f'bin_{n}', [0.10, 0.40, 0.20]).value
            bins[n] = tuple(float(v) for v in xyz)
        if 'default' not in bins:
            bins['default'] = bins[bin_names[0]]
        cfg.bins = bins
        self.cfg = cfg

        self.data_dir = os.path.expanduser(p('data_dir', '/workspaces/CV_lab/data').value)
        self.hand_eye_file = p('hand_eye_file', '').value or default_config_path('hand_eye.npz')
        self.goal_file = os.path.join(self.data_dir, f'ibvs_goal_{cfg.perception}.npz')

        he = HandEye.from_file(self.hand_eye_file)
        goal = None
        if cfg.control == 'ibvs' and os.path.exists(self.goal_file):
            goal = load_goal(self.goal_file, cfg.standoff)
            self.goal_source = self.goal_file
        else:
            self.goal_source = 'pseudo (from hand-eye)'
        self.core = PickCore(cfg, he, ibvs_goal=goal)
        self.label = 'default'
        self.clock = time.monotonic             # replaceable (tests run on simulated time)
        self.t0 = self.clock()
        self.n_events = 0
        self.trial_count = self._count_trials()

        self.create_subscription(Float64MultiArray, '/QArm_core_func/read_pos', self.on_joints, 10)
        self.create_subscription(Float64MultiArray, '/target/info', self.on_info, 10)
        self.create_subscription(String, '/target/label', self.on_label, 10)
        self.create_subscription(CameraInfo, '/camera/camera/color/camera_info', self.on_cam_info, 5)
        self.create_subscription(Empty, '/start_trigger', self.on_trigger, 10)
        self.create_subscription(Point, '/pick/teach', self.on_teach, 10)
        self.create_subscription(Empty, '/pick/park', self.on_park, 10)
        self.pub_cmd = self.create_publisher(Float64MultiArray, '/QArm_core_func/pos_cmds', 10)
        self.pub_grip = self.create_publisher(String, '/QArm_core_func/gripper_cmds', 10)
        self.pub_state = self.create_publisher(String, '/pick/state', 10)
        self.create_timer(cfg.dt, self.tick)

        self.get_logger().info(
            f'pick_manager: control={cfg.control} perception={cfg.perception} '
            f'hand-eye={self.hand_eye_file} ibvs goal={self.goal_source} '
            f'goal={np.round(self.core.ibvs_goal, 4)} data_dir={self.data_dir}')
        self.get_logger().info('Waiting for joint angles, then: ros2 topic pub -1 /start_trigger std_msgs/msg/Empty {}')

    def now(self):
        return self.clock() - self.t0

    # ------------------------------------------------------------ callbacks
    def on_joints(self, msg):
        if len(msg.data) >= 4:
            self.core.on_joints(self.now(), np.array(msg.data[:4], dtype=float))

    def on_label(self, msg):
        self.label = msg.data

    def on_info(self, msg):
        det, phi = info_to_detection(list(msg.data))
        if det is not None:
            self.core.on_detection(self.now(), det, phi, self.label if self.label in self.cfg.bins else 'default')

    def on_cam_info(self, msg):
        self.core.cfg.fx = float(msg.k[0])

    def on_trigger(self, _msg):
        if self.core.state != 'IDLE':
            self.get_logger().warn(f'Trigger ignored: busy ({self.core.state})')
            return
        if self.core.phi_meas is None:
            self.get_logger().warn('Trigger ignored: no joint angles yet (is qarm_comm_node running?)')
            return
        self.get_logger().info('Start trigger received')
        self.core.trigger()

    def on_park(self, _msg):
        ok = self.core.park()
        self.get_logger().info('Parking at the survey pose' if ok else f'Park ignored ({self.core.state})')

    def on_teach(self, msg):
        if self.cfg.control != 'ibvs':
            self.get_logger().warn('Teaching is for control:=ibvs')
            return
        p = np.array([msg.x, msg.y, msg.z])
        ok = self.core.teach(p)
        self.get_logger().info(f'Teach at {np.round(p, 4)}: {"started" if ok else "refused (see log)"}')

    # ------------------------------------------------------------ control loop
    def tick(self):
        before = self.core.taught_goal
        phi, grip = self.core.step(self.now())
        if phi is not None and self.core.state != 'IDLE':
            self.pub_cmd.publish(Float64MultiArray(data=[float(v) for v in phi]))
        if grip is not None:
            self.pub_grip.publish(String(data=grip))
        self.pub_state.publish(String(data=self.core.state))
        for t, text in self.core.events[self.n_events:]:
            self.get_logger().info(f'[{t:7.2f}s] {text}')
        self.n_events = len(self.core.events)
        if self.core.taught_goal is not None and self.core.taught_goal is not before:
            save_goal(self.goal_file, self.core.taught_goal, self.cfg.perception, self.cfg.standoff)
            self.goal_source = self.goal_file
            self.get_logger().info(f'Saved taught IBVS goal to {self.goal_file}')
        while self.core.finished_trials:
            self.write_trial(self.core.finished_trials.pop(0))

    # ------------------------------------------------------------ trial log
    def _count_trials(self):
        path = os.path.join(self.data_dir, 'trials.csv')
        if not os.path.exists(path):
            return 0
        with open(path, newline='', encoding='utf-8') as f:
            return max(0, sum(1 for _ in f) - 1)

    def write_trial(self, tr):
        os.makedirs(self.data_dir, exist_ok=True)
        path = os.path.join(self.data_dir, 'trials.csv')
        new = not os.path.exists(path)
        self.trial_count += 1

        def xyz(key):
            v = tr.get(key)
            return [f'{c:.4f}' for c in v] if v is not None else ['', '', '']

        row = [self.trial_count, time.strftime('%Y-%m-%d %H:%M:%S'), tr.get('control'), tr.get('perception'),
               self.label, tr.get('result', ''), f"{tr.get('t_end', 0) - tr.get('t_start', 0):.2f}",
               *xyz('estimate_survey'), *xyz('locked_grasp'), *xyz('tip_at_close'),
               f"{np.degrees(tr.get('wrist', 0.0)):.1f}", self.hand_eye_file, self.goal_source, '', '', '']
        with open(path, 'a', newline='', encoding='utf-8') as f:
            w = csv.writer(f)
            if new:
                w.writerow(TRIAL_FIELDS)
            w.writerow(row)
        self.get_logger().info(f'Trial {self.trial_count} ({tr.get("result")}) written to {path}: '
                               'fill in success (1/0) and grasp_error_mm after measuring')


def main(args=None):
    rclpy.init(args=args)
    node = PickManager()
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
