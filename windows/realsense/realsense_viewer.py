"""
Live RealSense viewer: the RGB image and a coloured point cloud, in two windows.

Run from the project folder with the qarm env:
    & $env:QARM_PYTHON windows\\realsense\\realsense_viewer.py

The camera has to be attached to Windows, not to WSL. If you gave it to the ROS container
with usbipd, detach it first (admin PowerShell):  usbipd detach --busid <BUSID>

Keys (with either window selected):  q  quit    r  reset the point-cloud view
Mouse in the point-cloud window:     left-drag  rotate    wheel  zoom
"""
import argparse
import sys

import cv2
import numpy as np
import pyrealsense2 as rs

WIN_RGB = "RealSense RGB"
WIN_CLOUD = "RealSense point cloud"


class CloudView:
    """Virtual camera for the point-cloud window: orbits a pivot point in front of the camera."""

    def __init__(self, pivot_z):
        self.pivot = np.array([0.0, 0.0, pivot_z])
        self.reset()

    def reset(self):
        self.yaw = 0.0        # rad, about the camera's vertical (y) axis
        self.pitch = 0.0      # rad, about the camera's horizontal (x) axis
        self.distance = 0.0   # m, extra distance between the virtual camera and the pivot
        self._last = None

    def rotation(self):
        cy, sy = np.cos(self.yaw), np.sin(self.yaw)
        cp, sp = np.cos(self.pitch), np.sin(self.pitch)
        r_yaw = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
        r_pitch = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]])
        return r_pitch @ r_yaw

    def on_mouse(self, event, x, y, flags, _param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self._last = (x, y)
        elif event == cv2.EVENT_LBUTTONUP:
            self._last = None
        elif event == cv2.EVENT_MOUSEMOVE and self._last is not None and flags & cv2.EVENT_FLAG_LBUTTON:
            dx, dy = x - self._last[0], y - self._last[1]
            self.yaw += 0.01 * dx
            self.pitch = float(np.clip(self.pitch - 0.01 * dy, -1.5, 1.5))
            self._last = (x, y)
        elif event == cv2.EVENT_MOUSEWHEEL:
            step = -0.05 if cv2.getMouseWheelDelta(flags) > 0 else 0.05   # wheel up = closer
            self.distance = float(np.clip(self.distance + step, -0.9 * self.pivot[2], 3.0))


def cloud_from_frames(depth_frame, color_frame, pc, max_range):
    """(N, 3) points in metres (camera frame: x right, y down, z forward) and their (N, 3) BGR colours."""
    pc.map_to(color_frame)
    points = pc.calculate(depth_frame)
    xyz = np.asanyarray(points.get_vertices()).view(np.float32).reshape(-1, 3)
    uv = np.asanyarray(points.get_texture_coordinates()).view(np.float32).reshape(-1, 2)

    color = np.asanyarray(color_frame.get_data())
    h, w = color.shape[:2]

    # keep points with a depth reading, inside the range, that land on the colour image
    keep = (xyz[:, 2] > 0) & (xyz[:, 2] < max_range)
    keep &= (uv[:, 0] >= 0) & (uv[:, 0] < 1) & (uv[:, 1] >= 0) & (uv[:, 1] < 1)
    xyz, uv = xyz[keep], uv[keep]

    cols = np.minimum((uv[:, 0] * w).astype(np.int32), w - 1)
    rows = np.minimum((uv[:, 1] * h).astype(np.int32), h - 1)
    return xyz, color[rows, cols]


def render_cloud(xyz, bgr, view, size):
    """Draw the points as seen from the virtual camera. Nearer points cover farther ones."""
    width, height = size
    # draw at half resolution, then enlarge: each point covers 2x2 pixels, so fewer holes
    w, h = width // 2, height // 2
    image = np.zeros((h, w, 3), np.uint8)

    if len(xyz):
        p = (xyz - view.pivot) @ view.rotation().T + view.pivot
        p[:, 2] += view.distance
        front = p[:, 2] > 0.05
        p, colours = p[front], bgr[front]

        f = 0.95 * w   # close to the D415 colour camera's field of view
        u = (f * p[:, 0] / p[:, 2] + w / 2).astype(np.int32)
        v = (f * p[:, 1] / p[:, 2] + h / 2).astype(np.int32)
        inside = (u >= 0) & (u < w) & (v >= 0) & (v < h)
        u, v, z, colours = u[inside], v[inside], p[inside, 2], colours[inside]

        order = np.argsort(-z)   # far to near; with repeated pixels the last (nearest) write stays
        image[v[order], u[order]] = colours[order]

        # fill one-pixel gaps between points (from rounding) with a neighbour's colour
        empty = ~image.any(axis=2)
        filled = cv2.dilate(image, np.ones((3, 3), np.uint8))
        image[empty] = filled[empty]

    image = cv2.resize(image, (width, height), interpolation=cv2.INTER_NEAREST)
    cv2.putText(image, "drag: rotate   wheel: zoom   r: reset   q: quit", (10, height - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
    return image


def window_closed(name):
    try:
        return cv2.getWindowProperty(name, cv2.WND_PROP_VISIBLE) < 1
    except cv2.error:
        return True


def main():
    ap = argparse.ArgumentParser(description="RealSense RGB + point cloud viewer (q to quit)")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--max-range", type=float, default=1.5, help="drop points farther than this (m)")
    ap.add_argument("--decimate", type=int, default=2, choices=[1, 2, 3, 4],
                    help="depth decimation: 2 keeps every 2nd pixel each way (faster)")
    args = ap.parse_args()

    devices = rs.context().query_devices()
    if len(devices) == 0:
        print("No RealSense camera found. Check the USB cable, and if the camera is attached to WSL "
              "for the ROS container, detach it: usbipd detach --busid <BUSID>")
        sys.exit(1)
    device = devices[0]
    print(f"Camera: {device.get_info(rs.camera_info.name)}, "
          f"serial {device.get_info(rs.camera_info.serial_number)}")

    config = rs.config()
    config.enable_stream(rs.stream.color, args.width, args.height, rs.format.bgr8, args.fps)
    config.enable_stream(rs.stream.depth, args.width, args.height, rs.format.z16, args.fps)

    pipeline = rs.pipeline()
    try:
        pipeline.start(config)
    except RuntimeError as error:
        print(f"Could not start the camera: {error}\n"
              f"Another program may be using it, or it may not support "
              f"{args.width}x{args.height} at {args.fps} fps.")
        sys.exit(1)

    pc = rs.pointcloud()
    decimate = rs.decimation_filter()
    decimate.set_option(rs.option.filter_magnitude, args.decimate)

    view = CloudView(pivot_z=0.5)
    cv2.namedWindow(WIN_RGB, cv2.WINDOW_AUTOSIZE)
    cv2.namedWindow(WIN_CLOUD, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WIN_CLOUD, view.on_mouse)
    print("Streaming. Press q in either window to stop.")

    try:
        while True:
            frames = pipeline.wait_for_frames()
            depth_frame = frames.get_depth_frame()
            color_frame = frames.get_color_frame()
            if not depth_frame or not color_frame:
                continue

            xyz, bgr = cloud_from_frames(decimate.process(depth_frame), color_frame, pc, args.max_range)

            cv2.imshow(WIN_RGB, np.asanyarray(color_frame.get_data()))
            cv2.imshow(WIN_CLOUD, render_cloud(xyz, bgr, view, (args.width, args.height)))

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q")) or window_closed(WIN_RGB) or window_closed(WIN_CLOUD):
                break
            if key in (ord("r"), ord("R")):
                view.reset()
    finally:
        pipeline.stop()
        cv2.destroyAllWindows()
        print("Camera stopped.")


if __name__ == "__main__":
    main()
