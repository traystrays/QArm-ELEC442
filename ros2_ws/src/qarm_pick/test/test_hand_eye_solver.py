"""solve_hand_eye.py recovers a known camera offset from synthetic, noisy poses."""
import importlib.util
import os

import cv2
import numpy as np

from qarm_pick.tools.hand_eye import DEFAULT_R, DEFAULT_T, HandEye, make_tf
from qarm_pick.tools.kinematics import forward_kinematics

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(HERE, '..', '..', '..', '..')
CANDIDATES = [os.path.join(REPO, 'windows', 'calibration', 'solve_hand_eye.py'),   # current layout
              os.path.join(REPO, 'windows', 'solve_hand_eye.py'),                  # before the calibration/ folder
              os.path.join(HERE, '..', 'windows', 'solve_hand_eye.py')]            # flat layout used while developing
spec = importlib.util.spec_from_file_location(
    'solve_hand_eye', next((p for p in CANDIDATES if os.path.exists(p)), CANDIDATES[0]))
she = importlib.util.module_from_spec(spec)
spec.loader.exec_module(she)


def synthetic(n=15, noise_mm=0.5, noise_deg=0.2, seed=0):
    rng = np.random.default_rng(seed)
    X = make_tf(DEFAULT_R, DEFAULT_T)
    T_board = make_tf(cv2.Rodrigues(np.array([0.1, -0.2, 0.3]))[0], [0.55, 0.05, -0.01])
    Rg, tg, Rc, tc = [], [], [], []
    for _ in range(n):
        q = np.radians([rng.uniform(-40, 40), rng.uniform(-45, 20), rng.uniform(20, 75), 0.0])
        T_g = forward_kinematics(q)
        T_cb = np.linalg.inv(T_g @ X) @ T_board
        dR = cv2.Rodrigues(rng.normal(0, np.radians(noise_deg), 3))[0]
        Rg.append(T_g[:3, :3]); tg.append(T_g[:3, 3])
        Rc.append(dR @ T_cb[:3, :3]); tc.append(T_cb[:3, 3] + rng.normal(0, noise_mm / 1000, 3))
    return np.array(Rg), np.array(tg), np.array(Rc), np.array(tc), X


def test_recovers_known_hand_eye(tmp_path):
    Rg, tg, Rc, tc, X = synthetic()
    res = she.solve_all(Rg, tg, Rc, tc)
    assert len(res) >= (4 if hasattr(cv2, "calibrateHandEye") else 1)
    best = she.best_method(res)
    r = res[best]
    assert np.linalg.norm(r['t'] - X[:3, 3]) < 0.005                    # within 5 mm
    assert she.angle_deg(r['R'], X[:3, :3]) < 0.5
    assert r['rms_mm'] < she.PASS_RMS_MM
    out = tmp_path / 'hand_eye.npz'
    she.write_npz(str(out), r['R'], r['t'], best, r['rms_mm'], r['max_angle_deg'], len(Rg))
    he = HandEye.from_file(str(out))                                     # the ROS side can read it
    assert np.allclose(he.X[:3, 3], r['t'], atol=1e-8)
    she.write_npz(str(out), r['R'], r['t'], best, r['rms_mm'], r['max_angle_deg'], len(Rg))
    assert len(list(tmp_path.glob('*.bak'))) == 1                        # the old file was backed up


def test_consistency_flags_a_wrong_matrix():
    Rg, tg, Rc, tc, X = synthetic(noise_mm=0.0, noise_deg=0.0)
    good = she.consistency(Rg, tg, Rc, tc, X[:3, :3], X[:3, 3])[0]
    bad = she.consistency(Rg, tg, Rc, tc, X[:3, :3], X[:3, 3] + [0.02, 0, 0])[0]
    assert good < 0.01 and bad > 5.0
