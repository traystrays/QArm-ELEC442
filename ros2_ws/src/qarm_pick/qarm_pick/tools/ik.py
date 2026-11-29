"""
Geometric inverse kinematics, ported from Lab 2 geometric_IK.py with these fixes:
- elbow upper limit is 75 deg (Lab 2 had 95)
- "no solution yet" uses np.inf instead of 0
- a candidate is kept only if FK puts the tip within 1 mm of the target
- returns None instead of "Fail"
"""
import numpy as np

from .kinematics import LAMBDA_1, LAMBDA_2, LAMBDA_3, BETA, tip_position, within_limits

REACH_TOL = 1e-3  # m


def ik_candidates(p, wrist):
    """All four analytic solutions as columns of a 4x4 array, or None if out of reach."""
    p = np.asarray(p, dtype=float)
    A = LAMBDA_2
    C = -LAMBDA_3
    H = LAMBDA_1 - p[2]
    r = np.hypot(p[0], p[1])
    D1, D2 = -r, r
    F = (D1**2 + H**2 - A**2 - C**2) / (2 * A)
    if C**2 - F**2 < 0:
        return None

    def j2(j3, D):
        M = A + C * np.sin(j3)
        N = -C * np.cos(j3)
        c = (D * M + H * N) / (M**2 + N**2)
        s = (H - N * c) / M
        return np.arctan2(s, c)

    root = np.sqrt(C**2 - F**2)
    th3 = np.array([2 * np.arctan2(C + root, F), 2 * np.arctan2(C - root, F)] * 2)
    th2 = np.array([j2(th3[0], D1), j2(th3[1], D1), j2(th3[2], D2), j2(th3[3], D2)])
    reach = LAMBDA_2 * np.cos(th2) - LAMBDA_3 * np.sin(th2 + th3)
    th1 = np.arctan2(p[1] / reach, p[0] / reach)

    phi = np.vstack([th1, th2 - BETA + np.pi / 2, th3 + BETA, np.full(4, float(wrist))])
    return np.mod(phi + np.pi, 2 * np.pi) - np.pi


def solve_ik(p, wrist, phi_prev):
    """
    Joint angles that put the tip at p (base frame, m) with the given wrist angle,
    choosing the valid solution closest to phi_prev. Returns None if there is none.
    """
    cands = ik_candidates(p, wrist)
    if cands is None:
        return None
    phi_prev = np.asarray(phi_prev, dtype=float)
    best, best_err = None, np.inf
    for i in range(4):
        q = cands[:, i]
        if not np.all(np.isfinite(q)) or not within_limits(q):
            continue
        if np.linalg.norm(tip_position(q) - p) > REACH_TOL:
            continue
        err = np.linalg.norm(q - phi_prev)
        if err < best_err:
            best, best_err = q.copy(), err
    return best
