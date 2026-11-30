"""
Closed-loop simulated picks: renderer -> perception -> PickCore -> ideal arm.
These take ~1 minute in total.
"""
import numpy as np
import pytest

from qarm_pick.sim.run import perturbed, run_pick, teach_goal
from qarm_pick.sim.scene import Obj
from qarm_pick.tools.hand_eye import HandEye

POSITIONS = [(0.45, 0.12), (0.56, -0.10)]


@pytest.mark.parametrize('control', ['pbvs', 'ibvs'])
@pytest.mark.parametrize('perception', ['A', 'B'])
def test_two_by_two_nominal(control, perception):
    for i, (x, y) in enumerate(POSITIONS):
        r = run_pick(control, perception, Obj(x, y), seed=i)
        assert r['success'], (control, perception, x, y, r['reason'], r['error_xy'], r['error_z'])
        assert r['limits_ok']
        assert r['min_tip_z'] >= 0.016 - 1e-9
        assert r['states'][-1] == 'IDLE' and 'RELEASE' in r['states']


def test_b_grasps_more_accurately_than_a_with_pbvs():
    obj = Obj(0.5, 0.05)
    a = run_pick('pbvs', 'A', obj)
    b = run_pick('pbvs', 'B', obj)
    err_a = np.hypot(a['error_xy'], a['error_z'])
    err_b = np.hypot(b['error_xy'], b['error_z'])
    assert err_b < 0.5 * err_a


def test_calibration_error_hurts_pbvs_not_taught_ibvs():
    he_true = HandEye()
    he_bad = perturbed(he_true, dx=0.02, rz_deg=5.0)        # 2 cm and 5 degrees off
    obj = Obj(0.5, -0.1)
    goal = teach_goal('A', Obj(0.45, 0.0), he_true, he_bad)
    assert goal is not None
    pbvs = run_pick('pbvs', 'A', obj, he_true, he_bad)
    ibvs = run_pick('ibvs', 'A', obj, he_true, he_bad, goal=goal)
    assert ibvs['success'] and ibvs['error_xy'] < 0.005
    assert pbvs['error_xy'] + abs(pbvs['error_z']) > 3 * (ibvs['error_xy'] + abs(ibvs['error_z']))


@pytest.mark.parametrize('control', ['pbvs', 'ibvs'])
def test_box_turns_wrist_to_its_yaw(control):
    obj = Obj(0.5, 0.05, box=(0.08, 0.03), yaw=np.radians(40), height=0.05)
    r = run_pick(control, 'B', obj)
    assert r['success'], r['reason']
    assert abs(np.degrees(r['trial']['wrist'])) > 5.0          # the wrist actually turned


def test_target_out_of_reach_aborts_safely():
    r = run_pick('pbvs', 'B', Obj(0.36, 0.0))                  # inside the standoff's dead zone
    assert not r['success']
    assert r['reason'].startswith('aborted')
    assert r['states'][-1] == 'IDLE'
