"""
Take pictures with the RealSense RGB camera: a live preview opens, and a photo is taken
only when you press the space bar.

From the command line, run from the project folder with the qarm env:
    & $env:QARM_PYTHON windows\\realsense\\capture_rgb.py
Keys (in the preview window):  space  take a photo    q  quit
Each photo is saved to windows\\realsense\\captures\\rgb_<date>_<time>.png, or with
--out NAME.png to NAME.png, NAME_2.png, NAME_3.png, ...

As a function (from other scripts):
    from capture_rgb import capture_rgb
    image = capture_rgb("photo.png")   # preview; space takes ONE photo, saves it, returns it
    image = capture_rgb()              # same, but returns the photo without saving
capture_rgb returns the BGR image (numpy array, height x width x 3), or None if you
pressed q or closed the window before taking a photo.

The camera has to be attached to Windows, not to WSL. If you gave it to the ROS container
with usbipd, detach it first (admin PowerShell):  usbipd detach --busid <BUSID>
Close realsense_viewer.py first: only one program can use the camera at a time.
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np
import pyrealsense2 as rs

HERE = os.path.dirname(os.path.abspath(__file__))
CAPTURE_DIR = os.path.join(HERE, "captures")
WIN = "RealSense RGB - space: take photo   q: quit"
KEY_SPACE = 32


def start_color_pipeline(width=640, height=480, fps=30):
    """Start a colour-only RealSense stream. Returns the running rs.pipeline (call .stop() when done)."""
    if len(rs.context().query_devices()) == 0:
        raise RuntimeError("No RealSense camera found. Check the USB cable, and if the camera is "
                           "attached to WSL for the ROS container, detach it: usbipd detach --busid <BUSID>")
    config = rs.config()
    config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
    pipeline = rs.pipeline()
    try:
        pipeline.start(config)
    except RuntimeError as error:
        raise RuntimeError(f"Could not start the camera: {error}. Another program may be using it, "
                           f"or it may not support {width}x{height} at {fps} fps.") from error
    return pipeline


def grab_color(pipeline, timeout_ms=5000):
    """Next colour frame from a running pipeline, as a BGR numpy array (a copy, safe to keep)."""
    while True:
        frames = pipeline.wait_for_frames(timeout_ms)
        color_frame = frames.get_color_frame()
        if color_frame:
            return np.asanyarray(color_frame.get_data()).copy()


def save_image(image, path=None):
    """Save a BGR image as PNG (lossless). Returns the path written."""
    path = path or os.path.join(CAPTURE_DIR, time.strftime("rgb_%Y%m%d_%H%M%S.png"))
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    if not cv2.imwrite(path, image):
        raise IOError(f"Could not write {path}")
    return path


def _numbered(out, n):
    """out for the first photo, then out_2, out_3, ... (None stays None: timestamped names)."""
    if out is None or n == 1:
        return out
    root, ext = os.path.splitext(out)
    return f"{root}_{n}{ext or '.png'}"


def _window_closed():
    try:
        return cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1
    except cv2.error:
        return True


def preview(on_photo, width=1280, height=720, fps=30):
    """
    Show the live RGB preview. Each space-bar press calls on_photo(image) with the frame
    shown at that moment; if on_photo returns True the preview closes. q or closing the
    window also closes it.
    """
    pipeline = start_color_pipeline(width, height, fps)
    cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
    taken = 0
    flash = 0
    try:
        while True:
            image = grab_color(pipeline)
            shown = image.copy()
            if flash:                       # brief white border after each photo
                cv2.rectangle(shown, (0, 0), (width - 1, height - 1), (255, 255, 255), 12)
                flash -= 1
            cv2.putText(shown, f"space: take photo   q: quit   photos: {taken}", (10, height - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1, cv2.LINE_AA)
            cv2.imshow(WIN, shown)

            key = cv2.waitKey(1) & 0xFF
            if key == KEY_SPACE:
                taken += 1
                flash = 5
                if on_photo(image):         # the clean frame, without the overlay text
                    break
            elif key in (ord("q"), ord("Q")) or _window_closed():
                break
    finally:
        pipeline.stop()
        cv2.destroyAllWindows()


def capture_rgb(path=None, width=640, height=480, fps=30, save=None):
    """
    Open the preview and wait for the space bar; return that one photo (BGR numpy array),
    or None if you quit first.

    path   where to save it; None with save=True uses captures/rgb_<date>_<time>.png
    save   None = save only if a path is given; True/False to force
    """
    result = {}

    def on_photo(image):
        result["image"] = image
        return True                         # one photo, then close

    preview(on_photo, width, height, fps)
    image = result.get("image")
    if image is not None and (save or (save is None and path is not None)):
        print(f"Saved {save_image(image, path)}")
    return image


def main():
    ap = argparse.ArgumentParser(description="RealSense RGB preview: space takes a photo, q quits")
    ap.add_argument("--out", help="file name for the photos (default: windows/realsense/captures/"
                                  "rgb_<date>_<time>.png); later photos get _2, _3, ...")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--fps", type=int, default=30)
    args = ap.parse_args()

    saved = []

    def on_photo(image):
        path = save_image(image, _numbered(args.out, len(saved) + 1))
        saved.append(path)
        print(f"Saved {path}")
        return False                        # keep the preview open for more photos

    print("Preview open. Space: take a photo   q: quit")
    try:
        preview(on_photo, args.width, args.height, args.fps)
    except RuntimeError as error:
        print(error)
        sys.exit(1)
    print(f"{len(saved)} photo(s) taken.")


if __name__ == "__main__":
    main()
