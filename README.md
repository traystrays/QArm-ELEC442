# ELEC442 QArm Project: Perception x Control

Pick-and-place on the Quanser QArm, comparing two ways of locating the object
(A: colour + one depth value, as in Lab 3; B: colour + point cloud) with two
ways of driving the arm to it (PBVS and IBVS). Built from Lab 3, which is left
unchanged in `ELEC442_Lab_3`.

Plan: [QArm Pick-and-Place: Perception x Control Plan](https://claude.ai/artifact/K7rxc6au2NiK8n33hEAbVe)

## File structure

```text
ELEC442-QArm/
├── README.md                      this file
├── Dockerfile                     course container recipe (ROS 2 Humble, RealSense, OpenCV), from Lab 3
├── .devcontainer/
│   └── devcontainer.json          VS Code "Reopen in Container" settings (build volumes renamed qarm-proj-*)
├── .gitignore
│
├── windows/                       runs on WINDOWS with $env:QARM_PYTHON, not in the container
│   ├── QArm_windows_server.py     drives the real arm; container connects to it on TCP port 5005
│   ├── constants.py               finds QArm_functions.py through the QARM_LAB_ENV variable
│   ├── hand_eye_calibration.py    ChArUco eye-in-hand calibration (plan Step 2)
│   ├── charuco_gen.py             makes a ChArUco board image for your screen
│   └── charuco_9x5_3cm.png        the default board
│
└── ros2_ws/                       ROS 2 workspace, runs INSIDE the container
    └── src/
        ├── qarm_core/             link to the arm (copied from Lab 3, unchanged)
        │   ├── qarm_core/
        │   │   ├── QArm_comm_node.py              node: qarm_comm_node
        │   │   └── QArm_interface_scripts/
        │   │       ├── QArmSocketClient.py        TCP client to the Windows server
        │   │       └── kinematics.py              Lab 3 copy, not used by qarm_pick
        │   ├── package.xml, setup.py, setup.cfg
        │   └── test/                              ROS style checks
        │
        └── qarm_pick/             this project's package
            ├── qarm_pick/
            │   ├── tools/                         shared maths, no ROS needed
            │   │   ├── kinematics.py              forward kinematics, joint limits
            │   │   ├── ik.py                      Lab 2 geometric IK, fixed
            │   │   └── hand_eye.py                hand-eye X, camera pose, deprojection
            │   ├── perception_a.py                TO WRITE (Step 3)
            │   ├── perception_b.py                TO WRITE (Step 4)
            │   └── pick_manager.py                TO WRITE (Steps 6 and 7)
            ├── launch/
            │   └── pick.launch.py                 TO WRITE
            ├── test/
            │   └── test_kinematics.py             FK/IK and camera-pose tests (9 pass)
            ├── package.xml, setup.py, setup.cfg
            └── resource/qarm_pick
```

`build/`, `install/` and `log/` appear under `ros2_ws/` after `colcon build`; they are not tracked in git.

## Nodes

| Node | Package | Status | Subscribes | Publishes | Job |
| --- | --- | --- | --- | --- | --- |
| `realsense2_camera` | installed in the image | Ready | (camera over USB/IP) | `/camera/camera/color/image_raw`, `/camera/camera/aligned_depth_to_color/image_raw`, `/camera/camera/color/camera_info` | Colour, depth (from the D415's IR stereo) and intrinsics |
| `qarm_comm_node` | `qarm_core` | Ready | `/QArm_core_func/pos_cmds`, `/QArm_core_func/gripper_cmds` | `/QArm_core_func/read_pos` | Forwards commands to the Windows server; publishes joint angles at 30 Hz |
| `perception_a` | `qarm_pick` | To write (Step 3) | colour, aligned depth, camera_info | `/target/cam`, `/target/info` | HSV mask, centroid, 5x5 patch depth: a point on the object's front surface (Lab 3 method) |
| `perception_b` | `qarm_pick` | To write (Step 4) | colour, aligned depth, camera_info, `/QArm_core_func/read_pos` | `/target/cam`, `/target/info` | Same mask, all masked pixels as a point cloud: object centre, height, yaw |
| `pick_manager` | `qarm_pick` | To write (Steps 6, 7) | `/target/cam`, `/target/info`, `/QArm_core_func/read_pos`, `/start_trigger` | `/QArm_core_func/pos_cmds`, `/QArm_core_func/gripper_cmds` | State machine with a PBVS or IBVS controller, Lab 2 IK for moves |

Not a ROS node, but needed: `windows/QArm_windows_server.py`, running on Windows the whole time.

**Shared topics this project adds**

- `/target/cam` (`geometry_msgs/PointStamped`, frame `cam`): the object in the camera frame, stamped with the image's own time. Both perception nodes publish it, so either controller can use either one.
- `/target/info` (`std_msgs/Float64MultiArray`): `[u, v, area, yaw, height]`. Perception A leaves yaw and height as NaN.

**Choosing a combination** (once `pick.launch.py` exists):

```bash
ros2 launch qarm_pick pick.launch.py perception:=A control:=pbvs   # or B / ibvs
ros2 topic pub -1 /start_trigger std_msgs/msg/Empty {}
```

## Run

Windows (arm server), from this folder:

```powershell
& $env:QARM_PYTHON windows\QArm_windows_server.py
```

Container (VS Code: Dev Containers: Reopen in Container):

```bash
cd /workspaces/CV_lab/ros2_ws
colcon build --symlink-install
source install/setup.bash
python3 -m pytest src/qarm_pick/test -q
```

The container mounts this folder at `/workspaces/CV_lab` because the course
image's `~/.bashrc` sources `/workspaces/CV_lab/ros2_ws/install/setup.bash`.
Open only one of Lab 3 and this project in a container at a time; both use
the RealSense and TCP port 5005.
