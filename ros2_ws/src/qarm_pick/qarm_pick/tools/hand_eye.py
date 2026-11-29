"""
Camera pose from the hand-eye calibration.

X = T_4_cam: camera frame in the tip frame {4}, measured with the wrist at 0.
The camera is mounted on link 3 (before the wrist), so its pose never depends
on the wrist angle:  T_0_cam(phi) = T_0_3(phi) @ Tz(LAMBDA_3) @ X
This avoids the wrist-sign question in Lab 3's cam2grip_tf_matrix.

Replace R_CAM2EE and T_CAM2EE with your re-run calibration (plan Step 2).
"""
import numpy as np

from .kinematics import LAMBDA_3, fk_frames

# Current values, copied from Lab 3 pbvs_lab/tools/hand_eye.py
R_CAM2EE = np.array([
    [3.08842282e-04, -9.94980279e-01, -1.00070717e-01],
    [9.99869111e-01, 1.92600287e-03, -1.60639702e-02],
    [1.61760701e-02, -1.00052658e-01, 9.94850642e-01],
])
T_CAM2EE = np.array([0.05519343, -0.02556944, -0.17291004])


def make_tf(R, t):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.ravel(t)
    return T


X = make_tf(R_CAM2EE, T_CAM2EE)          # T_4_cam at wrist = 0
T_3_CAM = make_tf(np.eye(3), [0.0, 0.0, LAMBDA_3]) @ X


def camera_pose(phi):
    """4x4 pose of the camera in the base frame for joint angles phi."""
    return fk_frames(phi)[2] @ T_3_CAM


def cam_to_base(p_cam, phi):
    """3D point from the camera frame to the base frame (m)."""
    return (camera_pose(phi) @ np.append(np.asarray(p_cam, dtype=float), 1.0))[:3]


def base_to_cam(p_base, phi):
    """3D point from the base frame to the camera frame (m)."""
    return (np.linalg.inv(camera_pose(phi)) @ np.append(np.asarray(p_base, dtype=float), 1.0))[:3]


def deproject(u, v, Z, fx, fy, cx, cy):
    """Pixel (u, v) with depth Z along the optical axis to a camera-frame point (m)."""
    return np.array([(u - cx) / fx * Z, (v - cy) / fy * Z, Z])
