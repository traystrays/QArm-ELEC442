import os
from glob import glob
from setuptools import find_packages, setup

package_name = 'qarm_pick'

setup(
    name=package_name,
    version='1.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob(os.path.join('launch', '*.launch.py'))),
        (os.path.join('share', package_name, 'config'), glob(os.path.join('config', '*.yaml')) + glob(os.path.join('config', '*.npz'))),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Tracy',
    maintainer_email='tracy@example.com',
    description='ELEC442 QArm pick-and-place: perception A/B x PBVS/IBVS',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'perception_a = qarm_pick.perception_node:main_a',
            'perception_b = qarm_pick.perception_node:main_b',
            'pick_manager = qarm_pick.pick_manager:main',
            'target_logger = qarm_pick.target_logger:main',
            'sim_pick = qarm_pick.sim.run:main',
        ],
    },
)
