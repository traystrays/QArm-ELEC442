import numpy as np
import pytest

from qarm_pick.tools.kinematics import forward_kinematics, tip_position, within_limits
from qarm_pick.tools.ik import solve_ik
from qarm_pick.tools.hand_eye import X, camera_pose, cam_to_base, base_to_cam


def test_fk_matches_course_values():
    # Lab 2 helper FK at all-zero joints: tip straight ahead, 0.45 m out
    p = tip_position(np.zeros(4))
    assert np.allclose(p, [0.45, 0.0, 0.49], atol=1e-6)


def test_ik_round_trip_over_grid():
    phi_prev = np.zeros(4)
    tested = 0
    for x in np.linspace(0.25, 0.6, 8):
        for y in np.linspace(-0.3, 0.3, 7):
            for z in np.linspace(0.05, 0.4, 6):
                q = solve_ik([x, y, z], 0.0, phi_prev)
                if q is None:
                    continue
                tested += 1
                assert within_limits(q)
                assert np.linalg.norm(tip_position(q) - [x, y, z]) < 1e-3
    assert tested > 100


@pytest.mark.parametrize("p, wrist, phi_prev", [
    ([0.3, 0.4, 0.35], 0.87, [0, 0, 0, 0]),
    ([-0.2, -0.2, 0.6], -2.62, [0, 0, 0, 0]),
])
def test_lab2_reachable_cases(p, wrist, phi_prev):
    q = solve_ik(p, wrist, phi_prev)
    assert q is not None
    assert np.allclose(tip_position(q), p, atol=1e-3)
    assert np.isclose(q[3], wrist)


@pytest.mark.parametrize("p, wrist", [
    ([0.3, 0.4, 0.35], 3.0),    # wrist outside +/-160 deg
    ([0.75, 0.3, 0.5], 0.0),    # out of reach
])
def test_lab2_failure_cases(p, wrist):
    assert solve_ik(p, wrist, np.zeros(4)) is None


def test_camera_pose_matches_hand_eye_at_wrist_zero():
    phi = np.radians([20.0, 10.0, -15.0, 0.0])
    assert np.allclose(camera_pose(phi), forward_kinematics(phi) @ X, atol=1e-9)


def test_camera_pose_ignores_wrist():
    phi = np.radians([20.0, 10.0, -15.0, 0.0])
    turned = phi.copy()
    turned[3] = np.radians(60.0)
    assert np.allclose(camera_pose(phi), camera_pose(turned), atol=1e-9)


def test_cam_base_round_trip():
    phi = np.radians([-30.0, 25.0, -10.0, 45.0])
    p = np.array([0.03, -0.02, 0.5])
    assert np.allclose(base_to_cam(cam_to_base(p, phi), phi), p, atol=1e-9)
