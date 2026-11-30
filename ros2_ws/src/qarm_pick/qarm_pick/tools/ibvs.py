"""
Image-based visual servoing (IBVS) maths, from Lab 3's ibvs_helper.py.

Features s = (x, y, Z): normalised image coordinates of the target point and its depth.
The camera rides on link 3, so joints 1 to 3 move it and the wrist does not:
3 features, 3 joints, a square system.

    s_dot = L(s) @ Jc(phi) @ q_dot      ->      q_dot = -lam * pinv(L @ Jc) @ (s - s*)
"""
import numpy as np

from .kinematics import fk_frames


def features_from_point(p_cam):
    """(x, y, Z) from a camera-frame point."""
    p = np.asarray(p_cam, dtype=float)
    return np.array([p[0] / p[2], p[1] / p[2], p[2]])


def point_from_features(s):
    x, y, Z = s
    return np.array([x * Z, y * Z, Z])


def interaction_matrix(x, y, Z):
    """3x6 matrix mapping the camera twist [v, w] (camera frame) to (x_dot, y_dot, Z_dot)."""
    if Z <= 1e-4:
        raise ValueError('Depth Z must be positive')
    return np.array([
        [-1.0 / Z, 0.0, x / Z, x * y, -(1.0 + x * x), y],
        [0.0, -1.0 / Z, y / Z, 1.0 + y * y, -x * y, -x],
        [0.0, 0.0, -1.0, -y * Z, x * Z, 0.0],
    ])


def camera_jacobian(phi, T_3_cam):
    """6x3 geometric Jacobian of the camera (twist in the camera frame) for joints 1 to 3."""
    T01, T02, T03, _ = fk_frames(phi)
    T_c0 = np.linalg.inv(T03 @ T_3_cam)
    J = np.zeros((6, 3))
    for i, T0i in enumerate([np.eye(4), T01, T02]):     # joint i+1 turns about z of frame i
        T_ci = T_c0 @ T0i
        z = T_ci[:3, 2]
        p = T_ci[:3, 3]
        J[:3, i] = np.cross(z, -p)
        J[3:, i] = z
    return J


def ibvs_qdot(s, s_star, phi, T_3_cam, lam=0.5, qdot_max=0.3):
    """
    Joint velocity for joints 1 to 3 (rad/s), scaled down as a whole (direction kept)
    so no joint exceeds qdot_max.
    """
    e = np.asarray(s, dtype=float) - np.asarray(s_star, dtype=float)
    LJ = interaction_matrix(*s) @ camera_jacobian(phi, T_3_cam)
    qdot = -lam * np.linalg.pinv(LJ) @ e
    peak = np.max(np.abs(qdot))
    if peak > qdot_max:
        qdot *= qdot_max / peak
    return qdot
