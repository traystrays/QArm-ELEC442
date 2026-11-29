import os
from glob import glob
from setuptools import find_packages, setup

package_name = 'qarm_pick'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob(os.path.join('launch', '*launch.py'))),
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
            # Added as the nodes are written (plan Steps 3, 4, 6, 7):
            # 'perception_a = qarm_pick.perception_a:main',
            # 'perception_b = qarm_pick.perception_b:main',
            # 'pick_manager = qarm_pick.pick_manager:main',
        ],
    },
)
