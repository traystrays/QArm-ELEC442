"""
Run both launch files' Python with stand-ins for launch / launch_ros, to check argument
parsing, node names, parameters and remappings without a ROS install.
"""
import importlib.util
import os
import sys
import types

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)


class Rec:
    def __init__(self, *args, **kw):
        self.args, self.kw = args, kw


class LaunchConfiguration:
    def __init__(self, name):
        self.name = name

    def perform(self, context):
        return context[self.name]


class OpaqueFunction:
    def __init__(self, function):
        self.function = function


def install_fake_launch():
    mods = {n: types.ModuleType(n) for n in (
        'launch', 'launch.actions', 'launch.conditions', 'launch.launch_description_sources',
        'launch.substitutions', 'launch_ros', 'launch_ros.actions', 'ament_index_python',
        'ament_index_python.packages')}
    mods['launch'].LaunchDescription = lambda items: list(items)
    mods['launch.actions'].DeclareLaunchArgument = Rec
    mods['launch.actions'].IncludeLaunchDescription = Rec
    mods['launch.actions'].OpaqueFunction = OpaqueFunction
    mods['launch.conditions'].IfCondition = Rec
    mods['launch.launch_description_sources'].PythonLaunchDescriptionSource = Rec
    mods['launch.substitutions'].LaunchConfiguration = LaunchConfiguration
    mods['launch_ros.actions'].Node = Rec
    mods['ament_index_python.packages'].get_package_share_directory = \
        lambda pkg: PKG if pkg == 'qarm_pick' else f'/opt/ros/humble/share/{pkg}'
    saved = {n: sys.modules.get(n) for n in mods}
    sys.modules.update(mods)
    return saved


def load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(PKG, 'launch', name + '.launch.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(autouse=True)
def fake_launch():
    saved = install_fake_launch()
    yield
    for n, m in saved.items():
        if m is None:
            sys.modules.pop(n, None)
        else:
            sys.modules[n] = m


def nodes_of(desc, context):
    out = []
    for item in desc:
        if isinstance(item, OpaqueFunction):
            out += item.function(context)
        elif isinstance(item, Rec) and 'package' in item.kw:
            out.append(item)
    return out


def test_pick_launch_builds_requested_combination():
    desc = load('pick').generate_launch_description()
    ctx = {'perception': 'b', 'control': 'IBVS', 'show': 'false'}
    nodes = nodes_of(desc, ctx)
    names = [n.kw['name'] for n in nodes]
    assert names == ['qarm_comm_node', 'perception_b', 'pick_manager']
    per = nodes[1].kw
    assert per['executable'] == 'perception_b'
    assert per['parameters'][0].endswith(os.path.join('config', 'params.yaml'))
    assert os.path.exists(per['parameters'][0])
    assert per['parameters'][1] == {'show': False}
    assert nodes[2].kw['parameters'][1] == {'perception': 'B', 'control': 'ibvs'}
    with pytest.raises(RuntimeError):
        nodes_of(desc, {'perception': 'C', 'control': 'pbvs', 'show': 'true'})


def test_perception_test_launch_remaps_and_parses_ground_truth():
    desc = load('perception_test').generate_launch_description()
    ctx = {'tag': 'pos3', 'gt': '[0.45, 0.10, 0.019]', 'show': 'true', 'comm': 'true'}
    nodes = nodes_of(desc, ctx)
    by = {n.kw['name']: n.kw for n in nodes}
    assert set(by) >= {'perception_a', 'perception_b', 'target_logger', 'pick_manager', 'qarm_comm_node'}
    assert ('/target/info', '/target_a/info') in by['perception_a']['remappings']
    assert ('/target/info', '/target_b/info') in by['perception_b']['remappings']
    assert by['target_logger']['parameters'][1] == {'tag': 'pos3', 'gt': [0.45, 0.10, 0.019]}
    with pytest.raises(RuntimeError):
        nodes_of(desc, dict(ctx, gt='[1, 2]'))


def test_params_yaml_is_valid_and_matches_node_names():
    import yaml
    with open(os.path.join(PKG, 'config', 'params.yaml')) as f:
        d = yaml.safe_load(f)
    assert {'perception_a', 'perception_b', 'pick_manager', 'target_logger'} <= set(d)
    pm = d['pick_manager']['ros__parameters']
    for name in pm['bin_names']:
        assert len(pm[f'bin_{name}']) == 3
    for node in ('perception_a', 'perception_b'):
        p = d[node]['ros__parameters']
        for c in p['colors']:
            assert len(p[f'{c}_lower']) == len(p[f'{c}_upper']) and len(p[f'{c}_lower']) % 3 == 0
            assert all(isinstance(v, int) for v in p[f'{c}_lower'] + p[f'{c}_upper'])   # ROS integer arrays
