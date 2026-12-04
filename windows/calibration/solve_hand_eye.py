"""
Solve the eye-in-hand calibration from recorded poses, compare OpenCV's five methods,
and write the best one to config/hand_eye.npz (plan Step 2, steps 3-4).

Input: the .npz saved by hand_eye_calibration.py, with arrays
    R_gripper2base (N,3,3), t_gripper2base (N,3), R_target2cam (N,3,3), t_target2cam (N,3)

Consistency check: the board never moved, so T_base_board = T_base_gripper @ X @ T_cam_board
must be the same for every pose. Its spread (RMS position, max angle) is the score.

    python solve_hand_eye.py handeye_data.npz            # report + write ../ros2_ws/src/qarm_pick/config/hand_eye.npz
    python solve_hand_eye.py handeye_data.npz --dry-run  # report only
"""
import argparse
import os
import shutil
import time

import cv2
import numpy as np

METHODS = {
    'TSAI': cv2.CALIB_HAND_EYE_TSAI,
    'PARK': cv2.CALIB_HAND_EYE_PARK,
    'HORAUD': cv2.CALIB_HAND_EYE_HORAUD,
    'ANDREFF': cv2.CALIB_HAND_EYE_ANDREFF,
    'DANIILIDIS': cv2.CALIB_HAND_EYE_DANIILIDIS,
}

PASS_RMS_MM = 5.0
PASS_ANGLE_DEG = 1.0


def tf(R, t):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.ravel(t)
    return T


def angle_deg(Ra, Rb):
    c = (np.trace(Ra.T @ Rb) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def consistency(R_g2b, t_g2b, R_t2c, t_t2c, R, t):
    """RMS position spread (mm) and max angle from the mean orientation (deg) of the board in the base frame."""
    X = tf(R, t)
    boards = [tf(Rg, tg) @ X @ tf(Rc, tc) for Rg, tg, Rc, tc in zip(R_g2b, t_g2b, R_t2c, t_t2c)]
    P = np.array([b[:3, 3] for b in boards])
    rms = 1000.0 * float(np.sqrt(np.mean(np.sum((P - P.mean(axis=0)) ** 2, axis=1))))
    U, _, Vt = np.linalg.svd(sum(b[:3, :3] for b in boards))
    R_mean = U @ Vt
    max_ang = max(angle_deg(R_mean, b[:3, :3]) for b in boards)
    return rms, max_ang, P.mean(axis=0)


def _log_rot(R):
    """Axis-angle vector of a rotation matrix."""
    return cv2.Rodrigues(np.asarray(R, dtype=np.float64))[0].ravel()


def park_martin(R_g2b, t_g2b, R_t2c, t_t2c):
    """
    Eye-in-hand AX = XB by Park & Martin (1994), in NumPy, over all pose pairs.
    Fallback for OpenCV builds without cv2.calibrateHandEye. Returns (R, t (3,1)).
    """
    G = [tf(R, t) for R, t in zip(R_g2b, t_g2b)]                  # gripper in base
    C = [tf(R, t) for R, t in zip(R_t2c, t_t2c)]                  # target in camera
    M = np.zeros((3, 3))
    pairs = []
    for i in range(len(G)):
        for j in range(i + 1, len(G)):
            A = np.linalg.inv(G[i]) @ G[j]                         # gripper motion
            B = C[i] @ np.linalg.inv(C[j])                         # camera motion
            a, b = _log_rot(A[:3, :3]), _log_rot(B[:3, :3])
            if np.linalg.norm(a) < 1e-3:                           # too little rotation to use
                continue
            M += np.outer(b, a)
            pairs.append((A, B))
    if len(pairs) < 2:
        raise ValueError('not enough rotation between poses')
    w, V = np.linalg.eigh(M.T @ M)
    if np.min(w) <= 1e-12:
        raise ValueError('rotation axes are degenerate: vary base yaw AND tilt')
    Rx = V @ np.diag(w ** -0.5) @ V.T @ M.T
    U, _, Vt = np.linalg.svd(Rx)                                   # clean up to a proper rotation
    Rx = U @ np.diag([1.0, 1.0, np.linalg.det(U @ Vt)]) @ Vt
    lhs = np.vstack([A[:3, :3] - np.eye(3) for A, _ in pairs])
    rhs = np.concatenate([Rx @ B[:3, 3] - A[:3, 3] for A, B in pairs])
    tx = np.linalg.lstsq(lhs, rhs, rcond=None)[0]
    return Rx, tx.reshape(3, 1)


def solve_all(R_g2b, t_g2b, R_t2c, t_t2c):
    """
    {method: dict(R, t, rms_mm, max_angle_deg)} for every method that succeeds: OpenCV's five
    when cv2.calibrateHandEye exists, otherwise the NumPy Park-Martin solver.
    """
    R_g2b = [np.asarray(r, dtype=np.float64) for r in R_g2b]
    t_g2b = [np.asarray(t, dtype=np.float64).reshape(3, 1) for t in t_g2b]
    R_t2c = [np.asarray(r, dtype=np.float64) for r in R_t2c]
    t_t2c = [np.asarray(t, dtype=np.float64).reshape(3, 1) for t in t_t2c]
    out = {}
    if hasattr(cv2, 'calibrateHandEye'):
        solvers = {name: (lambda f=flag: cv2.calibrateHandEye(R_g2b, t_g2b, R_t2c, t_t2c, method=f))
                   for name, flag in METHODS.items()}
    else:
        print(f'OpenCV {cv2.__version__} has no calibrateHandEye: using the NumPy Park-Martin solver')
        solvers = {'PARK_NUMPY': lambda: park_martin(R_g2b, t_g2b, R_t2c, t_t2c)}
    for name, solver in solvers.items():
        try:
            R, t = solver()
        except (cv2.error, ValueError, np.linalg.LinAlgError):
            continue
        if not np.all(np.isfinite(R)) or not np.all(np.isfinite(t)):
            continue
        rms, ang, board = consistency(R_g2b, t_g2b, R_t2c, t_t2c, R, t)
        out[name] = {'R': R, 't': np.ravel(t), 'rms_mm': rms, 'max_angle_deg': ang, 'board': board}
    return out


def write_npz(path, R, t, method, rms, ang, n_poses):
    """
    Save the calibration as .npz: R_cam2gripper (3,3), t_cam2gripper (3,), plus method,
    source, rms_mm, max_angle_deg, n_poses and date. An existing file is kept as a .bak copy.
    """
    if os.path.exists(path):
        backup = path[:-len('.npz')] + time.strftime('_%Y%m%d_%H%M%S.npz.bak')
        shutil.copy(path, backup)
        print(f'Previous calibration kept as {backup}')
    with open(path, 'wb') as f:                  # open() so numpy does not append another .npz
        np.savez(f,
                 R_cam2gripper=np.asarray(R, dtype=float).reshape(3, 3),
                 t_cam2gripper=np.asarray(t, dtype=float).reshape(3),
                 source=np.array('measured'), method=np.array(method),
                 rms_mm=np.array(float(rms)), max_angle_deg=np.array(float(ang)),
                 n_poses=np.array(int(n_poses)), date=np.array(time.strftime('%Y-%m-%d %H:%M')))


def report(results, n):
    print(f'\n{n} poses')
    print(f'{"method":<11} {"RMS (mm)":>9} {"max ang (deg)":>14}   t_cam2gripper (m)')
    for name, r in sorted(results.items(), key=lambda kv: kv[1]['rms_mm']):
        print(f'{name:<11} {r["rms_mm"]:9.2f} {r["max_angle_deg"]:14.2f}   {np.round(r["t"], 4)}')


def best_method(results):
    return min(results, key=lambda k: results[k]['rms_mm'] + 5.0 * results[k]['max_angle_deg'])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('npz')
    ap.add_argument('--out', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'ros2_ws',
                                                  'src', 'qarm_pick', 'config', 'hand_eye.npz'))
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()
    d = np.load(a.npz)
    n = len(d['R_gripper2base'])
    if n < 5:
        raise SystemExit(f'Only {n} poses; record at least 10 (15-20 is better).')
    results = solve_all(d['R_gripper2base'], d['t_gripper2base'], d['R_target2cam'], d['t_target2cam'])
    if not results:
        raise SystemExit('Every method failed: check that the poses vary in base yaw AND tilt.')
    report(results, n)
    best = best_method(results)
    r = results[best]
    ok = r['rms_mm'] < PASS_RMS_MM and r['max_angle_deg'] < PASS_ANGLE_DEG
    print(f'\nBest: {best}  ({"PASS" if ok else "FAIL: collect more, more varied poses"})')
    print('R_cam2gripper =\n', np.round(r['R'], 5))
    print('t_cam2gripper =', np.round(r['t'], 5))
    if not a.dry_run:
        out = os.path.abspath(a.out)
        write_npz(out, r['R'], r['t'], best, r['rms_mm'], r['max_angle_deg'], n)
        print(f'Written to {out}. In the container: colcon build --symlink-install, then restart the nodes.')


if __name__ == '__main__':
    main()
