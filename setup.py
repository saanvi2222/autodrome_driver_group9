from glob import glob
import os

from setuptools import setup

package_name = 'autodrome_driver_group_9'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages',
         ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'),
         glob('launch/*.launch.py')),
        (os.path.join('share', package_name, 'config'),
         glob('config/*')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Group 9',
    maintainer_email='group9@example.com',
    description='AUTODROME driver: A* global planner + pure pursuit',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'global_planner = '
            'autodrome_driver_group_9.global_planner_node:main',
            'pure_pursuit = autodrome_driver_group_9.pure_pursuit_node:main',
            'local_planner = '
            'autodrome_driver_group_9.local_planner_node:main',
        ],
    },
)
