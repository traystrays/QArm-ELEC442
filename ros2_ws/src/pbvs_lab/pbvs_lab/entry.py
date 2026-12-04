"""
Executables named as in the setup guide's original launch files (img_pr, state_mac).

The original launch files start these without parameters and under their own node names
(image_process_node, state_machine_node). qarm_pick/config/params.yaml keys its settings by
qarm_pick's node names, so each entry point loads the matching section itself and applies it
to whatever name the node runs under.
"""
import os
import sys
import tempfile

from ament_index_python.packages import get_package_share_directory


def _params_args(section):
    path = os.path.join(get_package_share_directory('qarm_pick'), 'config', 'params.yaml')
    with open(path) as f:
        lines = f.read().splitlines()
    # Copy the section's text as-is (ROS parses it, so value types stay exactly as in params.yaml)
    # and rename its header to /** so it applies under any node name.
    block, inside = [], False
    for line in lines:
        if line and not line[0].isspace() and not line.startswith('#'):
            inside = line.split(':')[0].strip() == section
            if inside:
                block.append('/**:')
                continue
        if inside:
            block.append(line)
    if not block:
        raise RuntimeError(f'no {section}: section in {path}')
    tmp = tempfile.NamedTemporaryFile('w', prefix=f'{section}_', suffix='.yaml', delete=False)
    tmp.write('\n'.join(block) + '\n')
    tmp.close()
    # params.yaml gives the shared /** settings, the copy the node's own. Inserted first, so a
    # --params-file or -p given on the command line still wins.
    files = ['--params-file', path, '--params-file', tmp.name]
    argv = list(sys.argv)
    if '--ros-args' in argv:
        i = argv.index('--ros-args') + 1
        return argv[:i] + files + argv[i:]
    return argv + ['--ros-args'] + files


def img_pr():
    """Image processing node: qarm_pick perception A (colour mask + one aligned depth value)."""
    from qarm_pick import perception_node
    perception_node.main(args=_params_args('perception_a'), method='A')


def state_mac():
    """State machine: qarm_pick pick_manager, PBVS with perception A. Start with /start_trigger."""
    from qarm_pick import pick_manager
    pick_manager.main(args=_params_args('pick_manager'))
