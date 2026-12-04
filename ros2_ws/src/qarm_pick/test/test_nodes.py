"""
End-to-end test of the ROS glue: perception node -> /target/info -> pick_manager ->
/QArm_core_func/pos_cmds -> simulated arm -> /QArm_core_func/read_pos, with fake rclpy.
"""
import csv
import os

import numpy as np
import pytest

from fake_ros import CameraInfo, Empty, Float64MultiArray, Image, Node, Point, install

BUS = install()

from qarm_pick.perception_node import INFO_FIELDS, PerceptionNode, default_config_path, parse_colors  # noqa: E402
from qarm_pick.pick_manager import PickManager, info_to_detection, load_goal       # noqa: E402
from qarm_pick.sim.scene import Obj, SimArm, intrinsics, render                    # noqa: E402
from qarm_pick.tools.hand_eye import HandEye                                       # noqa: E402
from qarm_pick.tools.kinematics import tip_position                                # noqa: E402


class FakeComm:
    """Stands in for qarm_comm_node + the Windows server + the arm."""

    def __init__(self, phi0):
        self.arm = SimArm(phi0)
        BUS.subs.setdefault('/QArm_core_func/pos_cmds', []).append(lambda m: self.arm.command(m.data))
        BUS.subs.setdefault('/QArm_core_func/gripper_cmds', []).append(lambda m: self.arm.command(None, m.data))

    def publish_joints(self):
        BUS.deliver('/QArm_core_func/read_pos', Float64MultiArray(data=list(self.arm.phi) + [0.0]))


def run_system(tmp_path, perception, control, obj, teach_at=None, max_ticks=2400):
    BUS.subs.clear()
    BUS.log.clear()
    Node.overrides = {
        f'perception_{perception.lower()}': {'show': False},
        'pick_manager': {'perception': perception, 'control': control, 'data_dir': str(tmp_path)},
    }
    per = PerceptionNode(perception)
    pm = PickManager()
    sim_t = [0.0]
    per.clock = lambda: sim_t[0]
    pm.clock = lambda: sim_t[0]
    pm.t0 = 0.0
    comm = FakeComm((0.0, 0.0, 0.0, 0.0))          # server starts the arm at all zeros
    K, size = intrinsics()
    BUS.deliver('/camera/camera/color/camera_info', CameraInfo(k=K.ravel()))
    # The simulated camera must sit where the nodes think it is: use the calibration they load.
    he = HandEye.from_file(default_config_path('hand_eye.npz'))
    tick_cb = pm.timers[0][1]
    dt = pm.timers[0][0]

    def step(n):
        for _ in range(n):
            comm.publish_joints()
            if int(round(sim_t[0] / dt)) % 3 == 0:
                bgr, depth = render(he.camera_pose(comm.arm.phi), [obj], K, size, noise_mm=1.5)
                BUS.deliver('/camera/camera/aligned_depth_to_color/image_raw', Image(depth))
                BUS.deliver('/camera/camera/color/image_raw', Image(bgr, stamp=sim_t[0]))
            tick_cb()
            sim_t[0] += dt

    step(3)
    if teach_at is not None:
        BUS.deliver('/pick/teach', Point(*teach_at))
        for _ in range(max_ticks):
            step(1)
            if pm.core.state == 'IDLE' and pm.core.taught_goal is not None:
                break
    BUS.deliver('/start_trigger', Empty())
    seen = []
    for _ in range(max_ticks):
        step(1)
        if not seen or seen[-1] != pm.core.state:
            seen.append(pm.core.state)
        if pm.core.state == 'IDLE' and len(seen) > 2:
            break
    return pm, comm, seen


def test_parse_colors():
    c = parse_colors(['red'], {'red': [0, 1, 2, 170, 1, 2]}, {'red': [10, 255, 255, 180, 255, 255]})
    assert c['red'] == [([0, 1, 2], [10, 255, 255]), ([170, 1, 2], [180, 255, 255])]
    with pytest.raises(ValueError):
        parse_colors(['x'], {'x': [1, 2]}, {'x': [1, 2]})


def test_info_round_trip():
    data = list(range(len(INFO_FIELDS)))
    data[INFO_FIELDS.index('valid')] = 1.0
    det, phi = info_to_detection(data)
    assert det.p_cam is not None and np.allclose(phi, [10, 11, 12, 13])
    assert info_to_detection(data[:-1]) == (None, None)


@pytest.mark.parametrize('perception,control', [('B', 'pbvs'), ('A', 'ibvs')])
def test_full_pick_through_ros_nodes(tmp_path, perception, control):
    obj = Obj(0.48, 0.06)
    pm, comm, seen = run_system(tmp_path, perception, control, obj)
    assert 'CLOSE' in seen and 'RELEASE' in seen and seen[-1] == 'IDLE', seen
    closes = [p for g, p in comm.arm.grip_log if g == 'close']
    tip = tip_position(closes[0])
    assert np.hypot(*(tip - obj.centre)[:2]) < 0.012
    assert abs(tip[2] - obj.centre[2]) < obj.height / 2
    # trial row written
    with open(os.path.join(tmp_path, 'trials.csv'), newline='') as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1 and rows[0]['result'] == 'completed'
    assert rows[0]['control'] == control and rows[0]['perception'] == perception
    # never commanded below the floor
    cmds = [m.data for t, m in BUS.log if t == '/QArm_core_func/pos_cmds']
    assert min(tip_position(np.array(c))[2] for c in cmds) >= pm.cfg.floor_z - 1e-9


def test_teach_saves_goal(tmp_path):
    obj = Obj(0.45, 0.0)
    pm, comm, seen = run_system(tmp_path, 'A', 'ibvs', obj, teach_at=tuple(obj.centre))
    path = os.path.join(tmp_path, 'ibvs_goal_A.npz')
    assert os.path.exists(path)
    goal = load_goal(path, pm.cfg.standoff)
    assert np.allclose(goal, pm.core.ibvs_goal, rtol=0, atol=1e-8)
    assert 'RELEASE' in seen
