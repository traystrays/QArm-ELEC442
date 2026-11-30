"""
Closed-loop simulation of one pick: renderer -> perception (A or B) -> PickCore -> ideal arm.

The renderer uses the TRUE hand-eye matrix (where the camera really is); the controller
uses the ASSUMED one (your calibration). Making them differ reproduces a calibration error.

    python3 -m qarm_pick.sim.run --control pbvs --perception B --x 0.45 --y 0.05
"""
import argparse

import numpy as np

from ..tools.hand_eye import HandEye, make_tf
from ..tools.kinematics import tip_position, within_limits
from ..tools.pick_core import PickConfig, PickCore
from ..tools.vision import estimate_a, estimate_b
from .scene import Obj, SimArm, intrinsics, render

GREEN = [([35, 100, 100], [85, 255, 255])]


def perturbed(he, dx=0.0, dy=0.0, dz=0.0, rz_deg=0.0):
    """Copy of a HandEye with a translation (m) and a rotation about the camera z axis added."""
    c, s = np.cos(np.radians(rz_deg)), np.sin(np.radians(rz_deg))
    Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    X = he.X @ make_tf(Rz, [0, 0, 0])
    return HandEye(X[:3, :3], X[:3, 3] + np.array([dx, dy, dz]))


def run_pick(control, perception, obj, he_true=None, he_ctrl=None, goal=None, cfg_over=None,
             noise_mm=1.5, detect_every=3, max_time=120.0, seed=0, verbose=False):
    """
    Returns a dict with: success, reason, tip_at_close, error_xy, error_z, states, min_tip_z,
    duration, trial. 'success' = the gripper closed with the tip within 12 mm (x-y) and
    the object's height band, and the object was carried to the bin.
    """
    he_true = he_true or HandEye()
    he_ctrl = he_ctrl or HandEye()
    K, size = intrinsics()
    cfg = PickConfig(control=control, perception=perception, fx=K[0, 0])
    for k, v in (cfg_over or {}).items():
        setattr(cfg, k, v)
    core = PickCore(cfg, he_ctrl, ibvs_goal=goal)
    arm = SimArm(cfg.survey_pose)
    rng = np.random.default_rng(seed)
    t, tick = 0.0, 0
    core.on_joints(t, arm.phi)
    core.trigger()
    states, min_tip_z, limit_ok = [], np.inf, True
    while t < max_time:
        core.on_joints(t, arm.phi)
        if tick % detect_every == 0:
            phi_img = arm.phi.copy()
            T_true = he_true.camera_pose(phi_img)
            bgr, depth = render(T_true, [obj], K, size, noise_mm=noise_mm, rng=rng)
            if perception == 'A':
                det = estimate_a(bgr, depth, K, GREEN)
            else:
                det = estimate_b(bgr, depth, K, he_ctrl.camera_pose(phi_img), GREEN)
            core.on_detection(t, det, phi_img)
        phi_cmd, grip = core.step(t)
        arm.command(phi_cmd, grip)
        if phi_cmd is not None:
            min_tip_z = min(min_tip_z, tip_position(phi_cmd)[2])
            limit_ok &= within_limits(phi_cmd)
        if not states or states[-1] != core.state:
            states.append(core.state)
        t += cfg.dt
        tick += 1
        if core.state == 'IDLE' and len(states) > 1:
            break
    trial = core.finished_trials[-1] if core.finished_trials else {}
    closes = [p for g, p in arm.grip_log if g == 'close']
    out = {'states': states, 'trial': trial, 'min_tip_z': min_tip_z, 'limits_ok': limit_ok,
           'duration': t, 'events': core.events}
    if closes:
        tip = tip_position(closes[0])
        err = tip - obj.centre
        out.update(tip_at_close=tip, error_xy=float(np.hypot(err[0], err[1])), error_z=float(err[2]))
        in_band = abs(err[2]) <= obj.height / 2.0
        out['success'] = bool(out['error_xy'] <= 0.012 and in_band and 'RELEASE' in states)
    else:
        out.update(success=False, error_xy=float('nan'), error_z=float('nan'))
    out['reason'] = trial.get('result', 'timeout')
    if verbose:
        for e in core.events:
            print(f'{e[0]:7.2f}s  {e[1]}')
    return out


def teach_goal(perception, obj, he_true=None, he_ctrl=None, noise_mm=1.5, seed=0):
    """Simulated teach: object at a known spot, PickCore.teach records the image goal."""
    he_true = he_true or HandEye()
    he_ctrl = he_ctrl or HandEye()
    K, size = intrinsics()
    cfg = PickConfig(control='ibvs', perception=perception, fx=K[0, 0])
    core = PickCore(cfg, he_ctrl)
    arm = SimArm(cfg.survey_pose)
    rng = np.random.default_rng(seed)
    t = 0.0
    core.on_joints(t, arm.phi)
    assert core.teach(obj.centre)
    for tick in range(3000):
        core.on_joints(t, arm.phi)
        if tick % 3 == 0:
            bgr, depth = render(he_true.camera_pose(arm.phi), [obj], K, size, noise_mm=noise_mm, rng=rng)
            det = estimate_a(bgr, depth, K, GREEN) if perception == 'A' else \
                estimate_b(bgr, depth, K, he_ctrl.camera_pose(arm.phi), GREEN)
            core.on_detection(t, det, arm.phi.copy())
        phi_cmd, grip = core.step(t)
        arm.command(phi_cmd, grip)
        t += cfg.dt
        if core.state == 'IDLE' and tick > 5:
            break
    return core.taught_goal


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--control', default='pbvs', choices=['pbvs', 'ibvs'])
    ap.add_argument('--perception', default='B', choices=['A', 'B'])
    ap.add_argument('--x', type=float, default=0.45)
    ap.add_argument('--y', type=float, default=0.0)
    ap.add_argument('--calib-error', action='store_true', help='controller uses a hand-eye matrix off by 2 cm / 5 deg')
    ap.add_argument('--teach', action='store_true', help='IBVS: teach the goal first (on the true camera)')
    a = ap.parse_args()
    he_true = HandEye()
    he_ctrl = perturbed(he_true, dx=0.02, rz_deg=5.0) if a.calib_error else HandEye()
    goal = teach_goal(a.perception, Obj(0.45, 0.0), he_true, he_ctrl) if (a.teach and a.control == 'ibvs') else None
    r = run_pick(a.control, a.perception, Obj(a.x, a.y), he_true, he_ctrl, goal=goal, verbose=True)
    print(f"\nsuccess={r['success']}  xy error={r['error_xy'] * 1000:.1f} mm  z error={r['error_z'] * 1000:.1f} mm"
          f"  result={r['reason']}  sim time={r['duration']:.1f} s")


if __name__ == '__main__':
    main()
