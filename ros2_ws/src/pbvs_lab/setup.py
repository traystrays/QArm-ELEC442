import os
from glob import glob
from setuptools import setup

package_name = 'pbvs_lab'

setup(
    name=package_name,
    version='1.0.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob(os.path.join('launch', '*.launch.py'))),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Tracy',
    maintainer_email='tracy@example.com',
    description='Setup-guide entry points for PBVS (wraps qarm_pick)',
    license='MIT',
    entry_points={
        'console_scripts': [
            'img_pr = pbvs_lab.entry:img_pr',
            'state_mac = pbvs_lab.entry:state_mac',
        ],
    },
)
