"""
Camera pose from the hand-eye calibration.

X = T_4_cam: the camera frame in the tip frame {4}, solved with the wrist at 0.
The camera is mounted on link 3 (before the wrist), so its pose never depends on
the wrist angle:

    T_0_cam(phi) = T_0_3(phi) @ Tz(LAMBDA_3) @ X

This avoids the wrist-sign question in Lab 3's cam2grip_tf_matrix.

The calibration lives in config/hand_eye.npz (written by windows/solve_hand_eye.py).
DEFAULT_R / DEFAULT_T are the pseudo calibration used until you re-run it: the values
from Lab 3 pbvs_lab/tools/hand_eye.py.
"""
import numpy as np

from .kinematics import LAMBDA_3, fk_frames

DEFAULT_R = np.array([
    [3.08842282e-04, -9.94980279e-01, -1.00070717e-01],
    [9.99869111e-01, 1.92600287e-03, -1.60639702e-02],
    [1.61760701e-02, -1.00052658e-01, 9.94850642e-01],
])
DEFAULT_T = np.array([0.05519343, -0.02556944, -0.17291004])


def make_tf(R, t):
    T = np.eye(4)
    T[:3, :3] = np.asarray(R, dtype=float)
    T[:3, 3] = np.ravel(t)
    return T


def orthonormalize(R):
    """Nearest rotation matrix (SVD), so hand-typed values stay a valid rotation."""
    U, _, Vt = np.linalg.svd(np.asarray(R, dtype=float))
    R = U @ Vt
    if np.linalg.det(R) < 0:
        raise ValueError('matrix is a reflection, not a rotation')
    return R


def load_hand_eye(path):
    """Read R (3x3) and t (3,) from the .npz written by solve_hand_eye.py."""
    if not str(path).endswith('.npz'):
        raise ValueError(f'hand-eye calibration must be an .npz file, got {path}')
    with np.load(path, allow_pickle=False) as data:
        R = orthonormalize(np.array(data['R_cam2gripper'], dtype=float).reshape(3, 3))
        t = np.array(data['t_cam2gripper'], dtype=float).reshape(3)
    return R, t


class HandEye:
    """Camera pose and point transforms for one hand-eye calibration."""

    def __init__(self, R=None, t=None):
        R = DEFAULT_R if R is None else orthonormalize(R)
        t = DEFAULT_T if t is None else np.ravel(t)
        self.X = make_tf(R, t)                                       # T_4_cam at wrist = 0
        self.T_3_cam = make_tf(np.eye(3), [0.0, 0.0, LAMBDA_3]) @ self.X

    @classmethod
    def from_file(cls, path):
        R, t = load_hand_eye(path)
        return cls(R, t)

    def camera_pose(self, phi):
        """4x4 pose of the camera in the base frame for joint angles phi."""
        return fk_frames(phi)[2] @ self.T_3_cam

    def cam_to_base(self, p_cam, phi):
        """3D point from the camera frame to the base frame (m)."""
        return (self.camera_pose(phi) @ np.append(np.asarray(p_cam, dtype=float), 1.0))[:3]

    def base_to_cam(self, p_base, phi):
        """3D point from the base frame to the camera frame (m)."""
        T = self.camera_pose(phi)
        return T[:3, :3].T @ (np.asarray(p_base, dtype=float) - T[:3, 3])

    def tip_to_cam(self, p_tip):
        """Point given in the tip frame {4} (wrist at 0) into the camera frame."""
        Xi = np.linalg.inv(self.X)
        return (Xi @ np.append(np.asarray(p_tip, dtype=float), 1.0))[:3]


# Module-level helpers with the pseudo calibration (quick scripts and tests)
_DEFAULT = HandEye()
X = _DEFAULT.X
T_3_CAM = _DEFAULT.T_3_cam


def camera_pose(phi):
    return _DEFAULT.camera_pose(phi)


def cam_to_base(p_cam, phi):
    return _DEFAULT.cam_to_base(p_cam, phi)


def base_to_cam(p_base, phi):
    return _DEFAULT.base_to_cam(p_base, phi)


def deproject(u, v, Z, fx, fy, cx, cy):
    """Pixel (u, v) with depth Z along the optical axis to a camera-frame point (m)."""
    return np.array([(u - cx) / fx * Z, (v - cy) / fy * Z, Z])


def project(p_cam, fx, fy, cx, cy):
    """Camera-frame point to pixel (u, v)."""
    p = np.asarray(p_cam, dtype=float)
    return np.array([fx * p[0] / p[2] + cx, fy * p[1] / p[2] + cy])
