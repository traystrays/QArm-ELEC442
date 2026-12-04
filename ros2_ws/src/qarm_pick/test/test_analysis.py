"""Analysis scripts and the perception logger."""
import csv
import importlib.util
import os

import numpy as np
import pytest

from fake_ros import Float64MultiArray, Node, install

BUS = install()

from qarm_pick.perception_node import INFO_FIELDS, default_config_path   # noqa: E402
from qarm_pick.pick_manager import TRIAL_FIELDS            # noqa: E402
from qarm_pick.target_logger import TargetLogger           # noqa: E402
from qarm_pick.tools.hand_eye import HandEye               # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def _load_script(name):
    for base in (os.path.join(HERE, '..', '..', '..', '..', 'scripts'), os.path.join(HERE, '..', 'scripts')):
        path = os.path.join(base, name + '.py')
        if os.path.exists(path):
            spec = importlib.util.spec_from_file_location(name, path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    raise FileNotFoundError(name)


trials = _load_script('analyze_trials')
percep = _load_script('analyze_perception')


def test_wilson_interval_known_value():
    lo, hi = trials.wilson(8, 10)
    assert lo == pytest.approx(0.4902, abs=1e-3) and hi == pytest.approx(0.9433, abs=1e-3)
    assert trials.wilson(0, 0)[0] != trials.wilson(0, 0)[0]          # NaN


def write_trials(path, spec):
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(TRIAL_FIELDS)
        i = 0
        for (per, ctl), (k, n, err, t) in spec.items():
            for j in range(n):
                i += 1
                row = dict.fromkeys(TRIAL_FIELDS, '')
                row.update(trial_id=i, control=ctl, perception=per, result='completed' if j < k else 'aborted: x',
                           duration_s=t, success=1 if j < k else 0, grasp_error_mm=err)
                w.writerow([row[c] for c in TRIAL_FIELDS])
        row = dict.fromkeys(TRIAL_FIELDS, '')                            # an unscored row is ignored
        row.update(trial_id=i + 1, control='pbvs', perception='A')
        w.writerow([row[c] for c in TRIAL_FIELDS])


def test_trials_analysis_picks_winners(tmp_path):
    path = tmp_path / 'trials.csv'
    write_trials(path, {('A', 'pbvs'): (10, 18, 9.0, 20.0), ('B', 'pbvs'): (16, 18, 4.0, 21.0),
                        ('A', 'ibvs'): (15, 18, 6.0, 24.0), ('B', 'ibvs'): (17, 18, 3.0, 25.0)})
    rows = trials.load(str(path))
    assert len(rows) == 72
    text, per, ctl = trials.analyse(rows)
    assert per['A']['k'] == 25 and per['B']['k'] == 33
    assert 'Better perception: B by success rate' in text
    assert 'Better controller: IBVS by success rate' in text


def test_trials_tie_broken_by_grasp_error(tmp_path):
    path = tmp_path / 'trials.csv'
    write_trials(path, {('A', 'pbvs'): (9, 10, 8.0, 20.0), ('B', 'pbvs'): (9, 10, 3.0, 20.0),
                        ('A', 'ibvs'): (9, 10, 8.0, 20.0), ('B', 'ibvs'): (9, 10, 3.0, 20.0)})
    text, _, _ = trials.analyse(trials.load(str(path)))
    assert 'Better perception: B by grasp error' in text


def test_target_logger_and_perception_analysis(tmp_path):
    BUS.subs.clear()
    gt = [0.5, 0.05, 0.019]
    Node.overrides = {'target_logger': {'data_dir': str(tmp_path), 'tag': 'p1', 'gt': gt}}
    logger = TargetLogger()
    # The simulated camera must sit where the nodes think it is: use the calibration they load.
    he = HandEye.from_file(default_config_path('hand_eye.npz'))
    phi = np.array([0.0, -0.698, 1.222, 0.0])
    rng = np.random.default_rng(0)
    for method, bias in (('a', np.array([-0.02, 0.0, 0.015])), ('b', np.zeros(3))):
        for _ in range(20):
            p_base = np.array(gt) + bias + rng.normal(0, 0.001, 3)
            p_cam = he.base_to_cam(p_base, phi)
            vals = dict.fromkeys(INFO_FIELDS, 0.0)
            vals.update(px=p_cam[0], py=p_cam[1], pz=p_cam[2], Z=p_cam[2], valid=1.0, yaw=float('nan'),
                        height=float('nan'), table_z=float('nan'),
                        phi1=phi[0], phi2=phi[1], phi3=phi[2], phi4=phi[3])
            BUS.deliver(f'/target_{method}/info', Float64MultiArray(data=[vals[k] for k in INFO_FIELDS]))
    logger.report()
    logger.destroy_node()
    text, stats = percep.analyse(percep.load(str(tmp_path / 'perception_log.csv')))
    assert stats['A']['mean'][0] == pytest.approx(-20.0, abs=1.0)
    assert stats['A']['mean'][2] == pytest.approx(15.0, abs=1.0)
    assert np.all(np.abs(stats['B']['mean']) < 1.0)
    assert stats['B']['rate'] == 1.0
    assert 'More accurate (median 3D error): B' in text
