"""
Eye-in-hand calibration with a ChArUco board (plan Step 2, steps 3-4). Runs on Windows:

    & $env:QARM_PYTHON -m windows.calibration.hand_eye_calibration --hardware 1

(from the project folder; -m is needed because it imports windows.calibration.*)

Keys (in the camera window)
    n   move to the next pose in POSES
    r   record this pose (averages 5 frames; refuses if the arm moves, the board is barely
        visible, or the reprojection error is over 1 px)
    c   solve with every method, check consistency, write the best to
        ros2_ws/src/qarm_pick/config/hand_eye.npz
    q   quit (data is saved after every recorded pose)

Changes from your Lab 3 script: detector parameters are actually passed to the detector;
at least 12 ChArUco corners; frames averaged; reprojection-error check; joints checked
for stillness; every pose saved to windows/calib_data/*.npz; all five OpenCV methods
compared by board consistency (solve_hand_eye.py).

Before recording: measure one printed square with calipers and set SQUARE_LENGTH_M /
MARKER_LENGTH_M. Keep the wrist at 0 for every pose (the camera sits before the wrist).
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np
import pyrealsense2 as rs

from pal.products.qarm import QArm

import windows.calibration.constants as fp
import windows.calibration.solve_hand_eye as solve_hand_eye

directory_path = os.path.dirname(fp.path_to_interface)
if directory_path not in sys.path:
    sys.path.insert(0, directory_path)  # before the qarm env's lab-machine-env\QArm-control path
from QArm_functions import QArm_Lab_interface  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, 'calib_data')

# ---------------------------------------------------------------- board (measure it!)
SQUARES_X = 7
SQUARES_Y = 6
SQUARE_LENGTH_M = 0.0150       # measure one square with calipers
MARKER_LENGTH_M = 0.0110       # 75 % of the square on the provided board
DICTIONARY = cv2.aruco.DICT_4X4_100
LEGACY_PATTERN = True          # the printed board uses OpenCV's older ChArUco layout (0 corners without it)

MIN_CORNERS = 12
MAX_REPROJ_PX = 1.0
FRAMES_PER_POSE = 5
STILL_TOL_RAD = 0.002

# ---------------------------------------------------------------- poses (wrist always 0)
# Poses collected 2026-12-03 with QArm_keyboard_control.py (calibration on), one photo each
# in windows/realsense/captures/ (poses.csv). Wrist always 0. Press n to skip any pose where
# the board is not visible.
POSES_DEG = [
    [0.0, 18.6, 35.1, 0.0], [6.9, 29.7, 27.3, 0.0], [-11.7, 25.2, 27.3, 0.0], [-5.4, 36.9, 21.3, 0.0],
    [0.0, 31.2, 31.5, 0.0], [-9.6, 23.4, 34.8, 0.0], [0.0, 33.3, 22.5, 0.0], [-12.9, 15.3, 38.1, 0.0],
    [10.5, -21.3, 60.3, 0.0], [10.5, 8.7, 42.9, 0.0],
]
POSES = [np.deg2rad(p) for p in POSES_DEG]


def make_detector():
    dictionary = cv2.aruco.getPredefinedDictionary(DICTIONARY)
    board = cv2.aruco.CharucoBoard((SQUARES_X, SQUARES_Y), SQUARE_LENGTH_M, MARKER_LENGTH_M, dictionary)
    board.setLegacyPattern(LEGACY_PATTERN)
    det_params = cv2.aruco.DetectorParameters()
    det_params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.CharucoDetector(board, cv2.aruco.CharucoParameters(), det_params)
    return board, detector


def board_pose(frame, board, detector, K, dist, draw=None):
    """(R, t, n_corners, reprojection_px) of the board in the camera frame, or None."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    ch_corners, ch_ids, m_corners, m_ids = detector.detectBoard(gray)
    if draw is not None and m_ids is not None and len(m_ids) > 0:
        cv2.aruco.drawDetectedMarkers(draw, m_corners, m_ids)
    if ch_corners is None or len(ch_corners) < MIN_CORNERS:
        return None
    obj_pts, img_pts = board.matchImagePoints(ch_corners, ch_ids)
    ok, rvec, tvec = cv2.solvePnP(obj_pts, img_pts, K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return None
    proj, _ = cv2.projectPoints(obj_pts, rvec, tvec, K, dist)
    err = float(np.mean(np.linalg.norm(proj.reshape(-1, 2) - img_pts.reshape(-1, 2), axis=1)))
    if draw is not None:
        cv2.aruco.drawDetectedCornersCharuco(draw, ch_corners, ch_ids, (255, 0, 0))
        cv2.drawFrameAxes(draw, K, dist, rvec, tvec, 0.05)
    return cv2.Rodrigues(rvec)[0], tvec.ravel(), len(ch_corners), err


def mean_rotation(Rs):
    U, _, Vt = np.linalg.svd(np.sum(Rs, axis=0))
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt
    return R


def wait_for_camera(timeout_s=60):
    """Wait until Windows sees a RealSense, printing what to check. Exits after timeout_s."""
    if len(rs.context().query_devices()) > 0:
        return
    print('No RealSense found. Check:\n'
          '  1. usbipd list  (PowerShell) - if the camera shows "Attached", run in an admin PowerShell:\n'
          '         usbipd detach --busid <BUSID>\n'
          '  2. unplug and replug the camera (blue USB 3 port)\n'
          f'Waiting up to {timeout_s} s for the camera ... (Ctrl+C to stop)')
    start = time.time()
    while time.time() - start < timeout_s:
        time.sleep(1.0)
        if len(rs.context().query_devices()) > 0:
            print('Camera found.')
            time.sleep(2.0)   # let it finish starting before opening the stream
            return
    sys.exit('Still no RealSense camera; nothing was moved. Fix the USB connection and run again.')


# Colour mode: 640x480 at 30 fps, the same as windows/realsense/capture_rgb.py (the mode the
# pose photos were taken in). The intrinsics are read from this stream.
COLOR_MODES = [(640, 480, 30)]


def start_color_stream(attempts=5):
    """Start the colour stream, retrying if the camera is still settling. Returns (pipeline, profile)."""
    last_error = None
    for attempt in range(1, attempts + 1):
        try:
            dev = rs.context().query_devices()[0]
            usb = (dev.get_info(rs.camera_info.usb_type_descriptor)
                   if dev.supports(rs.camera_info.usb_type_descriptor) else '?')
            if attempt == 1:
                print(f'Camera: {dev.get_info(rs.camera_info.name)}, USB {usb}')
                if not usb.startswith('3'):
                    print('  Warning: not on USB 3 - use a blue USB 3 port, directly on the PC (no hub).')
            for w, h, fps in COLOR_MODES:
                pipeline = rs.pipeline()
                config = rs.config()
                config.enable_stream(rs.stream.color, w, h, rs.format.bgr8, fps)
                profile = pipeline.start(config)
                print(f'Colour stream: {w}x{h} at {fps} fps')
                return pipeline, profile
        except (RuntimeError, IndexError) as error:
            last_error = error
            print(f'  Camera not ready (attempt {attempt}/{attempts}): {error}')
            time.sleep(2.0)
    sys.exit(f'Could not start the RealSense: {last_error}\n'
             'Nothing was moved. Unplug the camera, plug it into a blue USB 3 port directly on the PC, '
             'wait 5 s and run again. Close any other program using it first (capture_rgb.py, '
             'realsense_viewer.py, RealSense Viewer, the Windows Camera app).')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--hardware', type=int, choices=[0, 1])
    args = ap.parse_args()
    os.makedirs(DATA_DIR, exist_ok=True)
    out_npz = os.path.join(DATA_DIR, time.strftime('handeye_%Y%m%d_%H%M%S.npz'))

    wait_for_camera()
    pipeline, profile = start_color_stream()
    intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
    K = np.array([[intr.fx, 0, intr.ppx], [0, intr.fy, intr.ppy], [0, 0, 1]], dtype=np.float64)
    dist = np.array(intr.coeffs, dtype=np.float64).reshape(-1, 1)
    board, detector = make_detector()

    data = {'R_gripper2base': [], 't_gripper2base': [], 'R_target2cam': [], 't_target2cam': [], 'phi': []}
    # calibration=True: the same sag correction as QArm_keyboard_control.py, so each pose puts the
    # arm where it was when the poses were collected (and the floor limit is 22 mm, not 61 mm).
    # The recorded data uses the MEASURED joints, so this does not bias the solution.
    helper = QArm_Lab_interface(hold_on_attach=True, calibration=True)
    order = np.random.permutation(len(POSES))
    idx = -1
    print(__doc__)

    mode = args.hardware
    while mode not in (0, 1):
        try:
            mode = int(input('Enter 1 for real hardware, 0 for simulation: '))
        except ValueError:
            mode = None

    try:
        with QArm(hardware=mode, readMode=0) as arm:
            helper.attach_QArm(arm)
            while True:
                frame = np.asanyarray(pipeline.wait_for_frames().get_color_frame().get_data())
                show = frame.copy()
                res = board_pose(frame, board, detector, K, dist, draw=show)
                txt = f'recorded {len(data["phi"])}'
                if res is not None:
                    txt += f' | corners {res[2]} | reproj {res[3]:.2f} px'
                cv2.putText(show, txt, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                cv2.imshow('Hand-eye calibration', show)
                key = cv2.waitKey(1) & 0xFF

                if key == ord('n'):
                    idx = (idx + 1) % len(POSES)
                    print(f'Moving to pose {order[idx]}: {POSES_DEG[order[idx]]} deg')
                    helper.write_to_arm(POSES[order[idx]].copy())

                elif key == ord('r'):
                    phi0 = np.array(helper.read_from_arm(), dtype=float)
                    Rs, ts, errs = [], [], []
                    for _ in range(FRAMES_PER_POSE):
                        f = np.asanyarray(pipeline.wait_for_frames().get_color_frame().get_data())
                        r = board_pose(f, board, detector, K, dist)
                        if r is not None:
                            Rs.append(r[0]); ts.append(r[1]); errs.append(r[3])
                    phi1 = np.array(helper.read_from_arm(), dtype=float)
                    if len(Rs) < FRAMES_PER_POSE:
                        print(f'Not recorded: board seen in {len(Rs)}/{FRAMES_PER_POSE} frames (need {MIN_CORNERS}+ corners)')
                    elif np.max(np.abs(phi1 - phi0)) > STILL_TOL_RAD:
                        print('Not recorded: the arm is still moving, wait and press r again')
                    elif max(errs) > MAX_REPROJ_PX:
                        print(f'Not recorded: reprojection error {max(errs):.2f} px > {MAX_REPROJ_PX}')
                    elif abs(phi1[3]) > np.radians(1.0):
                        print('Not recorded: the wrist must be at 0 deg')
                    else:
                        phi = (phi0 + phi1) / 2.0
                        t_ee, R_ee = helper.forward_kinematics(phi)
                        data['R_gripper2base'].append(np.asarray(R_ee, dtype=float))
                        data['t_gripper2base'].append(np.asarray(t_ee, dtype=float).ravel())
                        data['R_target2cam'].append(mean_rotation(np.array(Rs)))
                        data['t_target2cam'].append(np.mean(ts, axis=0))
                        data['phi'].append(phi)
                        np.savez(out_npz, **{k: np.array(v) for k, v in data.items()})
                        print(f'Pose {len(data["phi"])} recorded (reproj {np.mean(errs):.2f} px), saved to {out_npz}')

                elif key == ord('c'):
                    if len(data['phi']) < 5:
                        print(f'Need at least 5 poses, have {len(data["phi"])} (15-20 recommended)')
                        continue
                    results = solve_hand_eye.solve_all(data['R_gripper2base'], data['t_gripper2base'],
                                                       data['R_target2cam'], data['t_target2cam'])
                    if not results:
                        print('Every method failed: record poses that vary in base yaw AND tilt')
                        continue
                    solve_hand_eye.report(results, len(data['phi']))
                    best = solve_hand_eye.best_method(results)
                    r = results[best]
                    out_npz_he = os.path.join(HERE, '..', '..', 'ros2_ws', 'src', 'qarm_pick', 'config', 'hand_eye.npz')
                    solve_hand_eye.write_npz(os.path.abspath(out_npz_he), r['R'], r['t'], best, r['rms_mm'],
                                              r['max_angle_deg'], len(data['phi']))
                    print(f'Best: {best}. Written to {os.path.abspath(out_npz_he)}')

                elif key == ord('q'):
                    break
    finally:
        pipeline.stop()
        cv2.destroyAllWindows()
        helper.running = False


if __name__ == '__main__':
    main()
