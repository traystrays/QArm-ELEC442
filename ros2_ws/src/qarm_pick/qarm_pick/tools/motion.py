"""
Motion helpers: joint-space moves, straight-line Cartesian moves with the Lab 2 IK,
the pre-grasp pose, and the wrist angle for a given object yaw.

Every planner returns the WHOLE list of joint waypoints (one per control tick) or None,
so a move that cannot be completed is refused before the arm starts it.
"""
import numpy as np

from .ik import solve_ik
from .kinematics import approach_axis, forward_kinematics, tip_position, within_limits


def joint_path(q_from, q_to, qdot_max, dt):
    """Straight line in joint space, no joint faster than qdot_max (rad/s)."""
    q_from = np.asarray(q_from, dtype=float)
    q_to = np.asarray(q_to, dtype=float)
    if not within_limits(q_to):
        return None
    n = max(1, int(np.ceil(np.max(np.abs(q_to - q_from)) / (qdot_max * dt))))
    return [q_from + (q_to - q_from) * k / n for k in range(1, n + 1)]


def line_path(q_from, p_to, wrist_to, speed, dt, floor_z, max_jump=0.15):
    """
    Tip moves in a straight line from FK(q_from) to p_to at `speed` (m/s) while the wrist
    turns linearly to wrist_to. Returns waypoints, or None if any point is unreachable,
    below floor_z, or needs a joint jump larger than max_jump (rad) in one tick.
    """
    q_from = np.asarray(q_from, dtype=float)
    p_from = tip_position(q_from)
    p_to = np.asarray(p_to, dtype=float)
    if p_to[2] < floor_z - 1e-9:
        return None
    n = max(1, int(np.ceil(np.linalg.norm(p_to - p_from) / (speed * dt))))
    path, q = [], q_from
    for k in range(1, n + 1):
        a = k / n
        p = p_from + (p_to - p_from) * a
        w = q_from[3] + (wrist_to - q_from[3]) * a
        q_next = solve_ik(p, w, q)
        if q_next is None or np.max(np.abs(q_next - q)) > max_jump:
            return None
        path.append(q_next)
        q = q_next
    return path


def standoff_pose(p_obj, standoff, wrist, q_seed, iters=30, tol=1e-4):
    """
    Joint angles that put the object `standoff` metres in front of the tip, along the
    gripper axis: FK_tip(q) + standoff * z4(q) = p_obj. Fixed-point iteration.
    Returns (q, p_tip) or None.
    """
    p_obj = np.asarray(p_obj, dtype=float)
    q = solve_ik(p_obj, wrist, q_seed)
    if q is None:
        return None
    p_tip = p_obj - standoff * approach_axis(q)
    for _ in range(iters):
        q_new = solve_ik(p_tip, wrist, q)
        if q_new is None:
            return None
        p_next = p_obj - standoff * approach_axis(q_new)
        q = q_new
        if np.linalg.norm(p_next - p_tip) < tol:
            p_tip = p_next
            break
        p_tip = p_next
    else:
        return None
    q = solve_ik(p_tip, wrist, q)
    if q is None or np.linalg.norm(tip_position(q) + standoff * approach_axis(q) - p_obj) > 2e-3:
        return None
    return q, p_tip


def wrist_for_yaw(q, yaw, jaw_axis='y', step_deg=1.0, limit_deg=90.0):
    """
    Wrist angle that makes the jaws close ACROSS the object's long axis.
    q: arm pose at the grasp (joints 1-3 used). yaw: long-axis direction in the base
    frame (rad); NaN (round object) -> 0. jaw_axis: axis of frame {4} the jaws close along.
    """
    if yaw is None or not np.isfinite(yaw):
        return 0.0
    across = np.array([-np.sin(yaw), np.cos(yaw)])          # direction to close along
    col = {'x': 0, 'y': 1}[jaw_axis]
    best, best_score = 0.0, -1.0
    for w in np.radians(np.arange(-limit_deg, limit_deg + 1e-9, step_deg)):
        qq = np.array([q[0], q[1], q[2], w])
        jaw = forward_kinematics(qq)[:3, col][:2]
        nrm = np.linalg.norm(jaw)
        if nrm < 1e-6:
            continue
        score = abs(jaw @ across) / nrm
        if score > best_score + 1e-9 or (abs(score - best_score) <= 1e-9 and abs(w) < abs(best)):
            best, best_score = w, score
    return float(best)
