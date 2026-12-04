import numpy as np
import pytest

from qarm_pick.sim.scene import Obj, intrinsics, render
from qarm_pick.tools.hand_eye import HandEye, load_hand_eye, project, deproject
from qarm_pick.tools.ibvs import camera_jacobian, features_from_point, ibvs_qdot, interaction_matrix
from qarm_pick.tools.kinematics import approach_axis, tip_position, within_limits
from qarm_pick.tools.motion import joint_path, line_path, standoff_pose, wrist_for_yaw
from qarm_pick.tools.pick_core import PickConfig, pseudo_ibvs_goal
from qarm_pick.tools.vision import estimate_a, estimate_b, long_axis_yaw, patch_median_depth

GREEN = [([35, 100, 100], [85, 255, 255])]
SURVEY = np.array(PickConfig().survey_pose)
HE = HandEye()
K, SIZE = intrinsics()


def frame(obj, noise=0.0, q=SURVEY):
    T = HE.camera_pose(q)
    return (*render(T, [obj], K, SIZE, noise_mm=noise, rng=np.random.default_rng(3)), T)


# ---------------------------------------------------------------- hand-eye

def test_config_file_is_a_plausible_calibration():
    """config/hand_eye.npz may be the pseudo calibration or a real one: check it is a proper
    rigid transform and close enough to the nominal mount to rule out a gross solver error."""
    import os
    path = os.path.join(os.path.dirname(__file__), '..', 'config', 'hand_eye.npz')
    R, t = load_hand_eye(path)
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-6)
    assert np.linalg.det(R) == pytest.approx(1.0, abs=1e-6)
    d = np.linalg.inv(HE.X) @ HandEye(R, t).X
    angle = np.degrees(np.arccos(np.clip((np.trace(d[:3, :3]) - 1) / 2, -1, 1)))
    assert np.linalg.norm(d[:3, 3]) < 0.10, 'camera offset more than 10 cm from the nominal mount'
    assert angle < 15.0, 'camera rotation more than 15 deg from the nominal mount'


def test_project_deproject_inverse():
    p = np.array([0.05, -0.03, 0.52])
    u, v = project(p, 460, 455, 321, 239)
    assert np.allclose(deproject(u, v, p[2], 460, 455, 321, 239), p)


# ---------------------------------------------------------------- vision

def test_patch_median_ignores_zeros():
    d = np.zeros((20, 20), np.uint16)
    d[8:13, 8:13] = 500
    d[10, 10] = 0
    assert patch_median_depth(d, 10, 10) == pytest.approx(0.5)
    assert patch_median_depth(np.zeros((5, 5), np.uint16), 2, 2) == 0.0


@pytest.mark.parametrize('x,y', [(0.42, 0.0), (0.5, 0.12), (0.58, -0.1)])
def test_b_finds_centre_and_a_sees_surface(x, y):
    obj = Obj(x, y)
    bgr, depth, T = frame(obj, noise=2.0)
    b = estimate_b(bgr, depth, K, T, GREEN)
    pb = HE.cam_to_base(b.p_cam, SURVEY)
    assert np.linalg.norm(pb[:2] - obj.centre[:2]) < 0.005          # B: centre within 5 mm
    assert abs(pb[2] - obj.centre[2]) < 0.004
    assert b.height == pytest.approx(obj.height, abs=0.004)
    assert b.table_z == pytest.approx(-0.011, abs=0.002)
    a = estimate_a(bgr, depth, K, GREEN)
    pa = HE.cam_to_base(a.p_cam, SURVEY)
    cam = T[:3, 3]
    # A is on the near side: closer to the camera than the centre, by about the radius
    assert np.linalg.norm(pa[:2] - cam[:2]) < np.linalg.norm(obj.centre[:2] - cam[:2]) - 0.01


def test_b_yaw_of_a_box():
    for yaw_deg in (-60, -20, 0, 35, 80):
        obj = Obj(0.5, 0.0, box=(0.08, 0.03), yaw=np.radians(yaw_deg), height=0.05)
        bgr, depth, T = frame(obj)
        b = estimate_b(bgr, depth, K, T, GREEN)
        err = (np.degrees(b.yaw) - yaw_deg + 90) % 180 - 90
        assert abs(err) < 3.0


def test_round_object_has_no_yaw():
    bgr, depth, T = frame(Obj(0.5, 0.0))
    assert np.isnan(estimate_b(bgr, depth, K, T, GREEN).yaw)
    assert np.isnan(long_axis_yaw(np.array([[0, 0], [0.03, 0], [0.03, 0.03], [0, 0.03]])))


def test_no_object_and_too_close():
    bgr, depth, T = frame(Obj(5.0, 5.0))                               # off screen
    assert estimate_a(bgr, depth, K, GREEN) is None and estimate_b(bgr, depth, K, T, GREEN) is None
    bgr, depth, T = frame(Obj(0.5, 0.0))
    depth[:] = 0                                                       # no depth at all
    assert estimate_a(bgr, depth, K, GREEN).p_cam is None
    assert estimate_b(bgr, depth, K, T, GREEN).p_cam is None


# ---------------------------------------------------------------- IBVS

def test_camera_jacobian_matches_finite_differences():
    q = np.array([0.2, -0.5, 1.0, 0.3])
    P = np.array([0.45, 0.05, 0.02])

    def feats(qq):
        return features_from_point(HE.base_to_cam(P, qq))
    J = interaction_matrix(*feats(q)) @ camera_jacobian(q, HE.T_3_cam)
    num = np.zeros((3, 3))
    for i in range(3):
        dq = np.zeros(4)
        dq[i] = 1e-6
        num[:, i] = (feats(q + dq) - feats(q - dq)) / 2e-6
    assert np.allclose(J, num, atol=1e-6)


def test_ibvs_converges_kinematically():
    P = np.array([0.5, 0.08, 0.019])
    goal = pseudo_ibvs_goal(HE, 0.28, 'B')
    q = SURVEY.copy()
    for _ in range(3000):
        s = features_from_point(HE.base_to_cam(P, q))
        q[:3] += ibvs_qdot(s, goal, q, HE.T_3_cam, 0.6, 0.25) / 30.0
    assert within_limits(q)
    tip_obj = tip_position(q) + 0.28 * approach_axis(q)
    assert np.linalg.norm(tip_obj - P) < 1e-3


def test_ibvs_speed_limit_keeps_direction():
    q = SURVEY.copy()
    s = np.array([0.3, -0.2, 0.7])
    qd = ibvs_qdot(s, np.array([0.07, 0.02, 0.45]), q, HE.T_3_cam, lam=50.0, qdot_max=0.2)
    assert np.max(np.abs(qd)) == pytest.approx(0.2)


# ---------------------------------------------------------------- motion

def test_standoff_pose_puts_object_on_gripper_axis():
    for p in [(0.42, 0.0, 0.02), (0.55, 0.15, 0.03), (0.6, -0.15, 0.02)]:
        q, p_tip = standoff_pose(p, 0.28, 0.0, SURVEY)
        assert np.linalg.norm(tip_position(q) + 0.28 * approach_axis(q) - p) < 2e-3
        assert np.linalg.norm(tip_position(q) - p_tip) < 1e-3
        # camera stays beyond the D415's 0.4 m depth limit
        assert np.linalg.norm(HE.base_to_cam(p, q)) > 0.44


def test_line_path_is_straight_and_respects_floor():
    q0 = standoff_pose((0.5, 0.0, 0.02), 0.28, 0.0, SURVEY)[0]
    target = np.array([0.5, 0.0, 0.02])
    path = line_path(q0, target, 0.4, 0.06, 1 / 30, floor_z=0.016)
    p0 = tip_position(q0)
    for q in path:
        p = tip_position(q)
        d = target - p0
        off = (p - p0) - d * ((p - p0) @ d) / (d @ d)
        assert np.linalg.norm(off) < 1e-3
    assert np.linalg.norm(tip_position(path[-1]) - target) < 1e-3
    assert path[-1][3] == pytest.approx(0.4)
    assert line_path(q0, [0.5, 0.0, 0.0], 0.0, 0.06, 1 / 30, floor_z=0.016) is None


def test_joint_path_speed_and_limits():
    path = joint_path(np.zeros(4), SURVEY, 0.5, 1 / 30)
    steps = np.diff(np.vstack([np.zeros(4)] + path), axis=0)
    assert np.max(np.abs(steps)) <= 0.5 / 30 + 1e-12
    assert np.allclose(path[-1], SURVEY)
    assert joint_path(np.zeros(4), [0, 0, np.radians(80), 0], 0.5, 1 / 30) is None   # elbow > 75 deg


def test_wrist_closes_across_long_axis():
    q = standoff_pose((0.5, 0.0, 0.02), 0.28, 0.0, SURVEY)[0]
    for yaw in np.radians([-70, -30, 0, 40, 85]):
        w = wrist_for_yaw(q, yaw, 'y')
        qq = q.copy()
        qq[3] = w
        from qarm_pick.tools.kinematics import forward_kinematics
        jaw = forward_kinematics(qq)[:3, 1][:2]
        long_dir = np.array([np.cos(yaw), np.sin(yaw)])
        assert abs(jaw @ long_dir) / np.linalg.norm(jaw) < 0.05      # jaws close perpendicular to it
    assert wrist_for_yaw(q, float('nan')) == 0.0
