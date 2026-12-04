"""
Path used by the setup guide (5.3.1): python part1_python/QArm_windows_server.py
The server itself is windows/QArm_windows_server.py; this runs it unchanged.
"""
import os
import runpy
import sys

WINDOWS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'windows')
sys.path.insert(0, WINDOWS_DIR)   # the server imports constants.py from its own folder
runpy.run_path(os.path.join(WINDOWS_DIR, 'QArm_windows_server.py'), run_name='__main__')
