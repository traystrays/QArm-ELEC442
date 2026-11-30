"""
QArm forward kinematics shared by every node in this project.

Same frames and DH parameters as the course FK (QUANSER_ARM_FPK, used in
Lab 2, Lab 3 and hal.products.qarm), so frame {4} here is the frame the
hand-eye calibration was solved against.
"""
import numpy as np

L_1, L_2, L_3, L_4, L_5 = 0.1400, 0.3500, 0.0500, 0.2500, 0.1500
BETA = np.arctan(L_3 / L_2)
LAMBDA_1 = L_1
LAMBDA_2 = np.sqrt(L_2**2 + L_3**2)
LAMBDA_3 = L_4 + L_5

# Joint limits [base, shoulder, elbow, wrist] in rad (same as QArm_functions.py)
JOINT_MIN = np.radians([-170.0, -85.0, -95.0, -160.0])
JOINT_MAX = np.radians([170.0, 85.0, 75.0, 160.0])


def dh(a, alpha, d, theta):
    """Standard DH transform from frame {i} to frame {i-1}."""
    ct, st = np.cos(theta), np.sin(theta)
    ca, sa = np.cos(alpha), np.sin(alpha)
    return np.array([[ct, -st * ca, st * sa, a * ct],
                     [st, ct * ca, -ct * sa, a * st],
                     [0.0, sa, ca, d],
                     [0.0, 0.0, 0.0, 1.0]])


def fk_frames(phi):
    """Return [T01, T02, T03, T04] for joint angles phi (4,)."""
    phi = np.asarray(phi, dtype=float)
    th = np.array([phi[0], phi[1] + BETA - np.pi / 2, phi[2] - BETA, phi[3]])
    T01 = dh(0.0, -np.pi / 2, LAMBDA_1, th[0])
    T12 = dh(LAMBDA_2, 0.0, 0.0, th[1])
    T23 = dh(0.0, -np.pi / 2, 0.0, th[2])
    T34 = dh(0.0, 0.0, LAMBDA_3, th[3])
    T02 = T01 @ T12
    T03 = T02 @ T23
    return [T01, T02, T03, T03 @ T34]


def forward_kinematics(phi):
    """4x4 transform of the gripper tip frame {4} in the base frame {0}."""
    return fk_frames(phi)[3]


def tip_position(phi):
    """Gripper tip position in the base frame (m)."""
    return forward_kinematics(phi)[:3, 3]


def within_limits(phi):
    phi = np.asarray(phi, dtype=float)
    return bool(np.all(phi >= JOINT_MIN) and np.all(phi <= JOINT_MAX))


def approach_axis(phi):
    """Unit z axis of frame {4} in the base frame: the direction the gripper points."""
    return forward_kinematics(phi)[:3, 2]
