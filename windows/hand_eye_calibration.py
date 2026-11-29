import numpy as np
import cv2
import pyrealsense2 as rs
import os
import sys

from pal.products.qarm import QArm

import constants as fp

#* ==============================================================================
#* QARM INITIALIZATION
#* ==============================================================================
directory_path = os.path.dirname(fp.path_to_interface)
if directory_path not in sys.path:
    sys.path.append(directory_path)

from QArm_functions import QArm_Lab_interface
QArm_helper = QArm_Lab_interface()

#===============================================================================
# TODO: Create a list of poses to be used for calibration
#
# With the calibration target in place, we want to find a wide variety of poses that can see the target
# Later, we'll use 'n' to move to each of these poses and 'r' to record the data
#
# Hints:
#  - Place your Charuco board in front of the QArm
#  - At each pose, the camera must be able to see at least part of the board
#  - Try to find a wide variety of poses, the more variety the better
#  - Use the keyboard control script to find 10+ poses (record extra in case some poses don't work)
#  - Fill the positions list with the joint angles for each pose
#  - Ensure that the wrist joint (phi_4) is at 0 degrees always


positions = [ 
    np.deg2rad([21.9, 9.9, 0, 0]),
    np.deg2rad([7.2, 29.1, -21.6, 0]),
    np.deg2rad([-13.2, 42, -28.8, 0]),
    np.deg2rad([-4.5, -6.3, 22.2, 0]),
    np.deg2rad([9.6, -17.2, 38.1, 0]),
    np.deg2rad([-21.0, -9.6, 30.6, 0]),
    np.deg2rad([-3.6, 58.5, -60.6, 0]),
    np.deg2rad([9.3, 39.0, -39.9, 0]),
    np.deg2rad([-5.7, 73.5, -90.6, 0]),
    np.deg2rad([-7.8, 11.7, 10.2, 0])
]

# End of TODO
#===============================================================================

np.random.shuffle(positions)
position_idx = -1

def get_next_pose():
    global position_idx
    position_idx += 1
    if position_idx >= len(positions):
        print("No more poses available. Resetting sequence.")
        position_idx = 0
    return positions[position_idx]

#* ==============================================================================
#* REALSENSE & VISION SETUP
#* ==============================================================================
pipeline = rs.pipeline()
config = rs.config()
config.enable_stream(rs.stream.color, 1280, 720, rs.format.bgr8, 30)
profile = pipeline.start(config)

color_stream = profile.get_stream(rs.stream.color).as_video_stream_profile()
intrinsics = color_stream.get_intrinsics()

camera_matrix = np.array([
    [intrinsics.fx, 0, intrinsics.ppx],
    [0, intrinsics.fy, intrinsics.ppy],
    [0, 0, 1]
], dtype=np.float64)
dist_coeffs = np.array(intrinsics.coeffs, dtype=np.float64).reshape(-1, 1)

#===============================================================================
# TODO: make sure this matches with the generated board
# 
# The values are for the existing charuco board, if you make a custom one, make sure to update these

SQUARES_X = 9
SQUARES_Y = 5
SQUARE_LENGTH_M = 0.0300       # 3.0 cm
MARKER_LENGTH_M = 0.0225       # 2.25 cm (75% of square length)

# End of TODO
#===============================================================================

dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100)

# Initialize the ChArUco board layout internally
charuco_board = cv2.aruco.CharucoBoard(
    (SQUARES_X, SQUARES_Y), 
    SQUARE_LENGTH_M, 
    MARKER_LENGTH_M, 
    dictionary
)

detector_params = cv2.aruco.DetectorParameters()
detector_params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
charuco_detector = cv2.aruco.CharucoDetector(charuco_board)

def detect_board_pose(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    charuco_corners, charuco_ids, marker_corners, marker_ids = charuco_detector.detectBoard(gray)
    
    # Optional: Draw the detected ArUco markers if found
    if marker_ids is not None and len(marker_ids) > 0:
        cv2.aruco.drawDetectedMarkers(frame, marker_corners, marker_ids)
        
    # Check if we have enough ChArUco corners to estimate pose
    if charuco_corners is not None and len(charuco_corners) >= 4:
        cv2.aruco.drawDetectedCornersCharuco(frame, charuco_corners, charuco_ids, (255, 0, 0))
        
        # Map 2D image points to 3D board points
        obj_points, img_points = charuco_board.matchImagePoints(charuco_corners, charuco_ids)

        #===============================================================================
        # TODO: Estimate the traget position using OpenCV 
        # 
        # This step computes the position and rotation of the calibration target in the camera frame
        # We'll use these values to draw the axes on camera feed (and later to calculate the camera to gripper transformation)
        # 
        # Hint:
        # - Use cv2.solvePnP
        # - Use flag = cv2.SOLVEPNP_ITERATIVE
        # - Use the obj_points and img_points we just found
        # - return the rotation and translation vectors (rvec and tvec, respectively)
        # - Pass in comera_matrix and dist_coeffs to help the solver undistort the image
        
        # Estimate board pose
        valid, rvec, tvec = cv2.solvePnP(
            obj_points, 
            img_points, 
            camera_matrix, 
            dist_coeffs, 
            flags=cv2.SOLVEPNP_ITERATIVE
        )

        # End of TODO
        #===============================================================================
        
        if valid:
            return rvec, tvec
            
    return None, None

#* ==============================================================================
#* DATA COLLECTION & CALIBRATION LOOP
#* ==============================================================================
R_gripper2base_list = []
t_gripper2base_list = []
R_target2cam_list = []
t_target2cam_list = []

print("\n--- Hand-Eye Calibration ---")
print("Press 'r' to record a pose.")
print("Press 'n' to move to the next pose")
print("Press 'c' to compute calibration (minimum 5 poses, 10+ recommended).")
print("Press 'q' to quit.")

try:
    mode = "-1"
    while mode not in ["0", "1"]:
        mode = input("Enter 1 for real hardware, 0 for simulation: ")

    with QArm(hardware=int(mode), readMode=0) as myArm:
        QArm_helper.attach_QArm(myArm)
        
        while True:
            frames = pipeline.wait_for_frames()
            color_frame = frames.get_color_frame()
            if not color_frame:
                continue

            frame = np.asanyarray(color_frame.get_data())
            display_frame = frame.copy()
            
            rvec_cam, tvec_cam = detect_board_pose(display_frame)
            
            if rvec_cam is not None:
                cv2.drawFrameAxes(display_frame, camera_matrix, dist_coeffs, rvec_cam, tvec_cam, 0.05)
                
            cv2.putText(display_frame, f"Recorded Poses: {len(R_target2cam_list)}", 
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            cv2.imshow("Hand-Eye Calibration", display_frame)
            key = cv2.waitKey(1) & 0xFF
            
            # RECORD POSE
            if key == ord('r'):
                if rvec_cam is not None:
                    current_phi = QArm_helper.read_from_arm()
                    t_ee, R_ee = QArm_helper.forward_kinematics(current_phi)
                    
                    R_cam, _ = cv2.Rodrigues(rvec_cam)
                    
                    R_gripper2base_list.append(R_ee)
                    t_gripper2base_list.append(t_ee)
                    R_target2cam_list.append(R_cam)
                    t_target2cam_list.append(tvec_cam)
                    
                    print(f"Pose {len(R_target2cam_list)} recorded!")
                else:
                    print("Cannot record: Board not sufficiently visible.")

            # MOVE TO NEXT POSE
            elif key == ord('n'):
                QArm_helper.write_to_arm(get_next_pose())
                    
            # COMPUTE CALIBRATION
            elif key == ord('c'):
                if len(R_target2cam_list) < 5:
                    print(f"Not enough poses. Have {len(R_target2cam_list)}, need at least 5.")
                    continue
                    
                print("\nComputing calibration...")

                #===============================================================================
                #TODO: Run the Hand Eye Calibration algorithm
                #
                # This step computes the camera to gripper transformation using the collected data
                # Outputs the rotation matrix R_cam2gripper and translation vector t_cam2gripper
                #
                # Hints:
                #  - Using cv2.calibrateHandEye
                #  - It should take the 4 lists (R and t gripper2base lists and the R and t target2cam lists) as input
                #  - use the cv2.CALIB_HAND_EYE_TSAI method

                # Eye-In-Hand setup: Pass the raw lists directly
                R_cam2gripper, t_cam2gripper = cv2.calibrateHandEye(
                    R_gripper2base_list,
                    t_gripper2base_list,
                    R_target2cam_list,
                    t_target2cam_list,
                    method=cv2.CALIB_HAND_EYE_TSAI
                )

                # END of TODO
                #===============================================================================
                
                print("\n--- Calibration Complete ---")
                print("Rotation Matrix (Camera to Gripper):\n", R_cam2gripper)
                print("Translation Vector (Camera to Gripper):\n", t_cam2gripper)
                
            elif key == ord('q'):
                break

finally:
    pipeline.stop()
    cv2.destroyAllWindows()