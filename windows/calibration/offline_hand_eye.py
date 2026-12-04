"""
Offline eye-in-hand calibration from saved photos + joint angles (no arm or camera needed).

Input: windows/realsense/captures/poses.csv (photo, file, J1_deg..J4_deg) and the photos it names,
taken with capture_rgb.py while QArm_keyboard_control.py (calibration on) held each pose.

Steps
  1. Detect the ChArUco board in every photo (upscaled 2x so small/far boards are found).
  2. Camera intrinsics: the camera's FACTORY values, read from the RealSense exactly as Lab 3's
     hand_eye_calibration.py does (needs the camera attached to Windows; saved to
     color_intrinsics_factory_<w>x<h>.npz so later runs work without the camera). Or --intrinsics
     K.npz to load a saved file, or --estimate to estimate them from the photos instead.
  3. Board pose in each photo (solvePnP) -> R_target2cam, t_target2cam.
  4. Gripper pose from forward kinematics -> R_gripper2base, t_gripper2base. By default the joint
     angles are first sag-corrected exactly as QArm_Lab_interface(calibration=True) does before
     sending them, because those corrected angles are what the arm measures and what the pick
     pipeline later feeds to FK. --no-sag uses the angles as typed.
  5. Solve with all five OpenCV methods (solve_hand_eye.py), report consistency, write the best to
     ros2_ws/src/qarm_pick/config/hand_eye_intrinsic.npz (hand_eye.npz is not touched; an existing
     hand_eye_intrinsic.npz is kept as .bak). --dry-run writes nothing.

Run from the project folder:
    & $env:QARM_PYTHON windows\\calibration\\offline_hand_eye.py
"""
import argparse
import csv
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, 'ros2_ws', 'src', 'qarm_pick', 'qarm_pick', 'tools'))
sys.path.insert(0, os.path.join(ROOT, 'windows', 'qarm'))
import solve_hand_eye                      # noqa: E402
import kinematics as kin                   # noqa: E402  (same DH / frame {4} as the course FK)
import QArm_calibration as calib           # noqa: E402  (constants only)

# The printed board: 7 x 6 squares, 15 mm squares, 11 mm markers, DICT_4X4_50, OpenCV legacy layout
SQUARES_X, SQUARES_Y = 7, 6
SQUARE_LENGTH_M, MARKER_LENGTH_M = 0.015, 0.011
DICTIONARY = cv2.aruco.DICT_4X4_50
LEGACY_PATTERN = True
MIN_CORNERS = 8
UPSCALE = 2.0


def make_detector():
    board = cv2.aruco.CharucoBoard((SQUARES_X, SQUARES_Y), SQUARE_LENGTH_M, MARKER_LENGTH_M,
                                   cv2.aruco.getPredefinedDictionary(DICTIONARY))
    board.setLegacyPattern(LEGACY_PATTERN)
    p = cv2.aruco.DetectorParameters()
    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return board, cv2.aruco.CharucoDetector(board, cv2.aruco.CharucoParameters(), p)


def detect(gray, detector):
    """ChArUco corners (N,1,2) in ORIGINAL pixel coordinates and ids, or (None, None)."""
    big = cv2.resize(gray, None, fx=UPSCALE, fy=UPSCALE, interpolation=cv2.INTER_CUBIC)
    corners, ids, _, _ = detector.detectBoard(big)
    if corners is None or len(corners) < MIN_CORNERS:
        return None, None
    return (corners / UPSCALE).astype(np.float32), ids


def sag_corrected(phi):
    """Angles QArm_Lab_interface(calibration=True) sends for phi on hardware (same lift formula)."""
    phi = np.asarray(phi, dtype=float)
    p = kin.tip_position(phi)
    r = np.clip(np.hypot(p[0], p[1]), *calib.REACH_RANGE)
    target = p + np.array([0.0, 0.0, calib.HEIGHT_OFFSET_C0 + calib.HEIGHT_OFFSET_C1 * r])
    q = phi.copy()
    for _ in range(50):                    # Newton on joints 1-3, wrist unchanged
        err = target - kin.tip_position(q)
        if np.linalg.norm(err) < 1e-7:
            break
        J = np.zeros((3, 3))
        for j in range(3):
            dq = np.zeros(4); dq[j] = 1e-6
            J[:, j] = (kin.tip_position(q + dq) - kin.tip_position(q)) / 1e-6
        q[:3] += np.linalg.lstsq(J, err, rcond=None)[0]
    return q


def factory_intrinsics(width, height, fps=30):
    """Factory colour intrinsics from the RealSense, the same way Lab 3's hand_eye_calibration.py reads them."""
    import pyrealsense2 as rs
    if len(rs.context().query_devices()) == 0:
        sys.exit('No RealSense found. Attach it to Windows (not WSL), or pass --intrinsics FILE.npz / --estimate.')
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
    profile = pipeline.start(config)
    try:
        intrinsics = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
    finally:
        pipeline.stop()
    K = np.array([[intrinsics.fx, 0, intrinsics.ppx],
                  [0, intrinsics.fy, intrinsics.ppy],
                  [0, 0, 1]], dtype=np.float64)
    dist = np.array(intrinsics.coeffs, dtype=np.float64).reshape(-1, 1)
    return K, dist


def load_poses(csv_path):
    rows = []
    with open(csv_path, newline='') as f:
        for r in csv.DictReader(f):
            rows.append((r['file'], np.radians([float(r[k]) for k in ('J1_deg', 'J2_deg', 'J3_deg', 'J4_deg')])))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--captures', default=os.path.join(ROOT, 'windows', 'realsense', 'captures'))
    ap.add_argument('--intrinsics', help='.npz with K (3x3) and dist; default: read the factory values from the camera')
    ap.add_argument('--estimate', action='store_true', help='estimate the intrinsics from the photos (no camera needed)')
    ap.add_argument('--no-sag', action='store_true', help='use the joint angles as typed (no sag correction)')
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--out', default=os.path.join(ROOT, 'ros2_ws', 'src', 'qarm_pick', 'config', 'hand_eye_intrinsic.npz'),
                    help='where to write the result (default config/hand_eye_intrinsic.npz; hand_eye.npz is left alone)')
    a = ap.parse_args()

    board, detector = make_detector()
    poses = load_poses(os.path.join(a.captures, 'poses.csv'))
    used, size = [], None
    for name, phi in poses:
        img = cv2.imread(os.path.join(a.captures, name))
        if img is None:
            print(f'{name}: could not read, skipped'); continue
        size = img.shape[1], img.shape[0]
        corners, ids = detect(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), detector)
        if corners is None:
            print(f'{name}: board not found, skipped'); continue
        used.append((name, phi, corners, ids, img))
        print(f'{name}: {len(corners)} corners')
    if len(used) < 5:
        sys.exit(f'Only {len(used)} usable photos; need at least 5.')

    if a.intrinsics:
        d = np.load(a.intrinsics)
        K = d['K'].astype(float); dist = d['dist'].astype(float) if 'dist' in d else np.zeros(5)
        print(f'\nIntrinsics from {a.intrinsics}:')
        print(f'  fx {K[0,0]:.2f}  fy {K[1,1]:.2f}  cx {K[0,2]:.2f}  cy {K[1,2]:.2f}  dist {np.round(np.ravel(dist), 4)}')
    elif not a.estimate:
        K, dist = factory_intrinsics(*size)
        print(f'\nFactory intrinsics from the camera ({size[0]}x{size[1]} colour stream):')
        print(f'  fx {K[0,0]:.2f}  fy {K[1,1]:.2f}  cx {K[0,2]:.2f}  cy {K[1,2]:.2f}  dist {np.round(np.ravel(dist), 4)}')
        kpath = os.path.join(HERE, 'color_intrinsics_factory_%dx%d.npz' % size)
        np.savez(kpath, K=K, dist=dist)
        print(f'  saved to {kpath} (reuse with --intrinsics)')
    else:
        # 9-10 views of one small board can't pin down the principal point (it drifted 70 px), so
        # keep it at the image centre and fx = fy; only the focal length is estimated.
        flags = (cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K1 | cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3
                 | cv2.CALIB_FIX_PRINCIPAL_POINT | cv2.CALIB_FIX_ASPECT_RATIO)
        f0 = 0.95 * size[0]                # rough D415 colour focal length, as a starting guess
        K0 = np.array([[f0, 0, size[0] / 2], [0, f0, size[1] / 2], [0, 0, 1]])
        obj, imgp = [], []
        for _, _, c, i, _ in used:
            o, p = board.matchImagePoints(c, i)
            obj.append(o); imgp.append(p)
        rms, K, dist, _, _ = cv2.calibrateCamera(obj, imgp, size, K0, np.zeros(5),
                                                 flags=flags | cv2.CALIB_USE_INTRINSIC_GUESS)
        print(f'\nIntrinsics estimated from {len(used)} photos ({size[0]}x{size[1]}), reprojection {rms:.2f} px:')
        print(f'  fx {K[0,0]:.1f}  fy {K[1,1]:.1f}  cx {K[0,2]:.1f}  cy {K[1,2]:.1f}  (centre and zero distortion fixed)')
        if not a.dry_run:
            kpath = os.path.join(HERE, 'color_intrinsics_%dx%d.npz' % size)
            np.savez(kpath, K=K, dist=dist, rms_px=rms, size=np.array(size))
            print(f'  saved to {kpath}')

    print('\nCamera matrix K =')
    print(np.array2string(K, precision=3, suppress_small=True))
    print('Distortion coefficients =', np.array2string(np.ravel(dist), precision=5, suppress_small=True))

    R_g2b, t_g2b, R_t2c, t_t2c = [], [], [], []
    print(f'\n{"photo":<26}{"reproj px":>10}{"board dist m":>14}   joints sent (deg)')
    for name, phi, c, i, img in used:
        o, p = board.matchImagePoints(c, i)
        ok, rvec, tvec = cv2.solvePnP(o, p, K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
        proj, _ = cv2.projectPoints(o, rvec, tvec, K, dist)
        err = float(np.mean(np.linalg.norm(proj.reshape(-1, 2) - p.reshape(-1, 2), axis=1)))
        q = phi if a.no_sag else sag_corrected(phi)
        T = kin.forward_kinematics(q)
        R_g2b.append(T[:3, :3]); t_g2b.append(T[:3, 3])
        R_t2c.append(cv2.Rodrigues(rvec)[0]); t_t2c.append(tvec.ravel())
        print(f'{name:<26}{err:10.2f}{np.linalg.norm(tvec):14.3f}   {np.round(np.degrees(q), 1)}')

    results = solve_hand_eye.solve_all(R_g2b, t_g2b, R_t2c, t_t2c)
    if not results:
        sys.exit('Every method failed: the poses need more variety in base yaw AND tilt.')
    solve_hand_eye.report(results, len(used))
    best = solve_hand_eye.best_method(results)
    r = results[best]
    verdict = ('PASS' if r['rms_mm'] <= solve_hand_eye.PASS_RMS_MM and
               r['max_angle_deg'] <= solve_hand_eye.PASS_ANGLE_DEG else 'CHECK')
    print(f'\nBest: {best}  board spread {r["rms_mm"]:.1f} mm RMS, {r["max_angle_deg"]:.2f} deg max  -> {verdict}')
    print('R_cam2gripper =\n', np.round(r['R'], 4))
    print('t_cam2gripper (m) =', np.round(r['t'], 4))
    if a.dry_run:
        print('\n--dry-run: nothing written')
    else:
        solve_hand_eye.write_npz(a.out, r['R'], r['t'], best, r['rms_mm'], r['max_angle_deg'], len(used))
        print(f'Written to {a.out}')


if __name__ == '__main__':
    main()
