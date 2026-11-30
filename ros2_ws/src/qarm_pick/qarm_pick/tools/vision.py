"""
Perception methods A and B, free of ROS so they can be unit-tested.

A (Lab 3 baseline): HSV mask -> largest blob -> centroid (u, v) -> median depth of a
  5x5 patch at the centroid -> deproject. Gives a point on the object's surface
  facing the camera.

B (point cloud): the same mask, eroded -> every masked pixel with valid depth -> 3D
  points in the base frame -> outlier and table removal -> top face -> object centre,
  height and yaw. Gives the grasp point at the object's centre, half way up.

Both return a Detection with the same fields, so either controller can use either one.
"""
import warnings
from dataclasses import dataclass, field

import cv2
import numpy as np

from .hand_eye import deproject, project

NAN = float('nan')


@dataclass
class Detection:
    u: float                       # pixel of the published point (A: centroid, B: projected centre)
    v: float
    area: float                    # blob area (px)
    Z: float                       # depth of the published point along the optical axis (m), NaN if unknown
    p_cam: np.ndarray = None       # 3D point in the camera frame (m), None if depth invalid
    yaw: float = NAN               # object long-axis direction in the base frame (rad), NaN if round/unknown
    height: float = NAN            # object height above the table (m)
    table_z: float = NAN           # measured table height in the base frame (m), B only
    n_points: int = 0              # points used (B)
    extra: dict = field(default_factory=dict)

    def info_array(self):
        """Layout of /target/info: [u, v, area, Z, yaw, height, table_z]."""
        return [float(self.u), float(self.v), float(self.area), float(self.Z),
                float(self.yaw), float(self.height), float(self.table_z)]


# ---------------------------------------------------------------- shared steps

def hsv_mask(bgr, hsv_ranges, blur=5, morph=5):
    """
    Binary mask (uint8 0/255) of pixels inside any of the HSV ranges.
    hsv_ranges: list of (lower[3], upper[3]); red needs two ranges (0-10 and 170-180).
    """
    img = cv2.GaussianBlur(bgr, (blur, blur), 0) if blur > 1 else bgr
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = np.zeros(hsv.shape[:2], np.uint8)
    for lo, hi in hsv_ranges:
        mask |= cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
    if morph > 1:
        k = np.ones((morph, morph), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    return mask


def largest_blob(mask, min_area=400):
    """(blob_mask, area, u, v) of the largest contour, or None."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    c = max(contours, key=cv2.contourArea)
    M = cv2.moments(c)
    if M['m00'] < min_area:
        return None
    blob = np.zeros_like(mask)
    cv2.drawContours(blob, [c], -1, 255, thickness=cv2.FILLED)
    return blob, float(M['m00']), M['m10'] / M['m00'], M['m01'] / M['m00']


def patch_median_depth(depth_mm, u, v, kernel=5):
    """Median of the valid (non-zero) depths in a kernel x kernel patch, in metres; 0 if none."""
    h, w = depth_mm.shape[:2]
    cx, cy, r = int(round(u)), int(round(v)), kernel // 2
    patch = depth_mm[max(0, cy - r):min(h, cy + r + 1), max(0, cx - r):min(w, cx + r + 1)]
    valid = patch[(patch > 0) & np.isfinite(patch)]
    if valid.size == 0:
        return 0.0
    return float(np.median(valid)) / 1000.0


def temporal_median(depth_frames):
    """Per-pixel median of a list of depth images (mm), ignoring zeros. Returns float mm (0 = no data)."""
    stack = np.stack([d.astype(np.float32) for d in depth_frames])
    stack[stack <= 0] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)      # all-NaN pixels -> NaN -> 0 below
        med = np.nanmedian(stack, axis=0)
    return np.nan_to_num(med, nan=0.0)


# ---------------------------------------------------------------- method A

def estimate_a(bgr, depth_mm, K, hsv_ranges, z_min=0.4, z_max=1.0, min_area=400, kernel=5):
    """Lab 3 method. Returns a Detection (p_cam None when depth is out of range) or None."""
    blob = largest_blob(hsv_mask(bgr, hsv_ranges), min_area)
    if blob is None:
        return None
    _, area, u, v = blob
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    Z = patch_median_depth(depth_mm, u, v, kernel)
    if not (z_min < Z < z_max):
        return Detection(u, v, area, NAN)
    return Detection(u, v, area, Z, p_cam=deproject(u, v, Z, fx, fy, cx, cy))


# ---------------------------------------------------------------- method B

def long_axis_yaw(xy, round_aspect=1.25):
    """
    Direction of the long side of the minimum-area rectangle around 2D points (m), in
    (-pi/2, pi/2]; NaN if the footprint is roughly round/square (aspect < round_aspect).
    Uses the rectangle's corners, so it does not depend on OpenCV's angle convention.
    """
    box = cv2.boxPoints(cv2.minAreaRect((np.asarray(xy) * 1000.0).astype(np.float32)))
    e1, e2 = box[1] - box[0], box[2] - box[1]
    l1, l2 = np.linalg.norm(e1), np.linalg.norm(e2)
    if max(l1, l2) / max(1e-6, min(l1, l2)) < round_aspect:
        return NAN
    e = e1 if l1 >= l2 else e2
    yaw = np.arctan2(e[1], e[0])
    if yaw <= -np.pi / 2:
        yaw += np.pi
    elif yaw > np.pi / 2:
        yaw -= np.pi
    return float(yaw)


def _deproject_pixels(us, vs, Z, K):
    return np.stack([(us - K[0, 2]) / K[0, 0] * Z, (vs - K[1, 2]) / K[1, 1] * Z, Z], axis=1)


def estimate_b(bgr, depth_mm, K, T0c, hsv_ranges, z_min=0.4, z_max=1.0, min_area=400,
               erode_px=1, table_z_default=-0.011, measure_table=True, top_band=0.008,
               min_top_points=15, object_radius=0.02, round_aspect=1.25):
    """
    Point-cloud method. depth_mm may be a single frame or a temporal median (float mm).
    T0c: 4x4 camera pose in the base frame at the image's time.
    Returns a Detection whose p_cam is the grasp point (object centre, half height), or None.
    """
    blob = largest_blob(hsv_mask(bgr, hsv_ranges), min_area)
    if blob is None:
        return None
    blob_mask, area, u0, v0 = blob
    R, t = T0c[:3, :3], T0c[:3, 3]

    # Object points: eroded mask, valid depth
    k = np.ones((2 * erode_px + 1, 2 * erode_px + 1), np.uint8)
    core = cv2.erode(blob_mask, k) if erode_px > 0 else blob_mask
    vs, us = np.nonzero(core)
    Zs = depth_mm[vs, us].astype(np.float64) / 1000.0
    ok = (Zs > z_min) & (Zs < z_max)
    if np.count_nonzero(ok) < min_top_points:
        return Detection(u0, v0, area, NAN)
    us, vs, Zs = us[ok].astype(float), vs[ok].astype(float), Zs[ok]

    # Outliers in depth: beyond 3 scaled MADs of the median
    med = np.median(Zs)
    mad = 1.4826 * np.median(np.abs(Zs - med)) + 1e-4
    keep = np.abs(Zs - med) < 3.0 * mad + 0.01
    P = _deproject_pixels(us[keep], vs[keep], Zs[keep], K) @ R.T + t       # base frame, N x 3

    # Table height from a ring of pixels around the blob
    table_z = table_z_default
    if measure_table:
        outer = cv2.dilate(blob_mask, np.ones((41, 41), np.uint8))
        inner = cv2.dilate(blob_mask, np.ones((15, 15), np.uint8))
        rv, ru = np.nonzero((outer > 0) & (inner == 0))
        rZ = depth_mm[rv, ru].astype(np.float64) / 1000.0
        rok = (rZ > z_min * 0.5) & (rZ < z_max * 1.5)
        if np.count_nonzero(rok) > 50:
            ring = _deproject_pixels(ru[rok].astype(float), rv[rok].astype(float), rZ[rok], K) @ R.T + t
            table_z = float(np.median(ring[:, 2]))

    P = P[P[:, 2] > table_z + 0.008]                                      # drop table points
    if len(P) < min_top_points:
        return Detection(u0, v0, area, NAN, table_z=table_z)

    z_top = float(np.percentile(P[:, 2], 95))
    top = P[P[:, 2] > z_top - top_band]
    height = z_top - table_z

    if len(top) >= min_top_points:
        # Centre of the top face's minimum-area rectangle: unlike the mean, it is not
        # pulled toward the camera by the denser side-wall points just under the rim
        rect = cv2.minAreaRect((top[:, :2] * 1000.0).astype(np.float32))
        cxy = np.array(rect[0], dtype=float) / 1000.0
        yaw = long_axis_yaw(top[:, :2], round_aspect)
    else:
        # Top face not visible (side view): visible-surface centroid pushed back by the radius
        vis = P[:, :2].mean(axis=0)
        away = vis - t[:2]
        cxy = vis + object_radius * away / max(1e-9, np.linalg.norm(away))
        yaw = NAN

    grasp = np.array([cxy[0], cxy[1], table_z + height / 2.0])
    p_cam = R.T @ (grasp - t)
    uv = project(p_cam, K[0, 0], K[1, 1], K[0, 2], K[1, 2])
    return Detection(uv[0], uv[1], area, float(p_cam[2]), p_cam=p_cam, yaw=yaw,
                     height=height, table_z=table_z, n_points=len(P),
                     extra={'centroid_uv': (u0, v0), 'top_points': len(top)})
