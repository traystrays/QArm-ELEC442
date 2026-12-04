import socket
import json
import threading
import time
import sys
import os
import numpy as np

from pal.products.qarm import QArm

import constants

directory_path = os.path.dirname(constants.path_to_interface)
if directory_path not in sys.path:
    sys.path.insert(0, directory_path)  # before the qarm env's lab-machine-env\QArm-control path
from QArm_functions import QArm_Lab_interface

HOST = '0.0.0.0'
PORT = 5005

def telemetry_stream_loop(conn, arm_helper, stop_event):
    """Continuously sends current joint states to the container at 50 Hz."""
    while not stop_event.is_set():
        try:
            phi = arm_helper.read_from_arm().tolist()
            telemetry = json.dumps({"status": "ok", "phi": phi}) + "\n"
            conn.sendall(telemetry.encode('utf-8'))
            time.sleep(0.02)  # 50 Hz
        except (socket.error, BrokenPipeError):
            break

# Changes from Lab 3: calibration on (windows\qarm\QArm_calibration.py sag correction, floor 22 mm
# above the table), and QArm_functions is loaded from windows\qarm (sys.path.insert above).
# The arm still goes to QArm.HOME_POSE (all joints 0) as soon as it is attached, as in Lab 3.
QArm_helper = QArm_Lab_interface(calibration=True)

mode = "-1"
while(int(mode) != 0 and int(mode) != 1):
    mode = input("Enter 1 for real hardware, 0 for simulation: ")

with QArm(hardware=int(mode), readMode=0) as myArm:
    QArm_helper.attach_QArm(myArm)

    server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server_socket.bind((HOST, PORT))
    server_socket.listen(1)
    print(f"Server listening on {PORT}...")

    while True:
        conn, addr = server_socket.accept()
        print(f"Connected: {addr}")
        stop_stream = threading.Event()
        
        # Start streaming telemetry to client
        stream_thread = threading.Thread(
            target=telemetry_stream_loop, 
            args=(conn, QArm_helper, stop_stream), 
            daemon=True
        )
        stream_thread.start()
        
        file_reader = conn.makefile('r', encoding='utf-8')
        try:
            for line in file_reader:
                msg = json.loads(line)
                cmd_type = msg.get("cmd_type")
                
                if cmd_type == "write_to_arm":
                    QArm_helper.write_to_arm(msg.get("target_phi"))
                elif cmd_type == "set_gripper":
                    state = msg.get("gripper_state")
                    QArm_helper.close_gripper() if state == "close" else QArm_helper.open_gripper()
        except Exception as e:
            print(f"Client disconnected: {e}")
        finally:
            stop_stream.set()
            conn.close()