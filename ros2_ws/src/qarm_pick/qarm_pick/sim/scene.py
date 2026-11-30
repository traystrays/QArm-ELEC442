"""
Tiny RGB-D simulator for testing without hardware.

Renders what the wrist camera would see: a grey table at TABLE_Z and upright coloured
objects (cylinders or boxes), by casting one ray per pixel. Depth is Z along the optical
axis in millimetres (uint16), like RealSense aligned depth; pixels closer than min_range
read 0, as the D415 does.

The arm is ideal: it reaches each commanded joint vector at the next tick.
"""
from dataclasses import dataclass

import numpy as np

TABLE_Z = -0.011
TABLE_BGR = (95, 95, 95)
GREEN_BGR = (40, 170, 40)
RED_BGR = (40, 40, 190)


@dataclass
class Obj:
    x: float
    y: float
    height: float = 0.06
    radius: float = 0.02            # cylinder radius
    box: tuple = None               # (length, width) for a box; None = cylinder
    yaw: float = 0.0                # box long-axis direction (rad)
    bgr: tuple = GREEN_BGR

    @property
    def centre(self):
        return np.array([self.x, self.y, TABLE_Z + self.height / 2.0])


def intrinsics(w=640, h=480, fx=460.0, fy=460.0):
    return np.array([[fx, 0.0, w / 2.0], [0.0, fy, h / 2.0], [0.0, 0.0, 1.0]]), (w, h)


def render(T0c, objects, K, size=(640, 480), min_range=0.3, max_range=3.0, noise_mm=0.0, rng=None):
    """Returns (bgr uint8 HxWx3, depth uint16 HxW in mm)."""
    w, h = size
    us, vs = np.meshgrid(np.arange(w) + 0.0, np.arange(h) + 0.0)
    dirs_c = np.stack([(us - K[0, 2]) / K[0, 0], (vs - K[1, 2]) / K[1, 1], np.ones_like(us)], axis=-1)  # z = 1
    R, o = T0c[:3, :3], T0c[:3, 3]
    d = dirs_c @ R.T                                        # world direction per pixel, scaled so cam-z = 1
    t_best = np.full((h, w), np.inf)
    colour = np.zeros((h, w, 3), np.uint8)

    # Table plane
    with np.errstate(divide='ignore', invalid='ignore'):
        tt = (TABLE_Z - o[2]) / d[..., 2]
    ok = np.isfinite(tt) & (tt > 0)
    t_best[ok] = tt[ok]
    colour[ok] = TABLE_BGR

    for ob in objects:
        z0, z1 = TABLE_Z, TABLE_Z + ob.height
        if ob.box is None:
            # side: |(o + t d)_xy - c|^2 = r^2
            ox, oy = o[0] - ob.x, o[1] - ob.y
            a = d[..., 0] ** 2 + d[..., 1] ** 2
            b = 2 * (ox * d[..., 0] + oy * d[..., 1])
            cc = ox * ox + oy * oy - ob.radius ** 2
            disc = b * b - 4 * a * cc
            with np.errstate(invalid='ignore', divide='ignore'):
                ts = (-b - np.sqrt(disc)) / (2 * a)
            zs = o[2] + ts * d[..., 2]
            hit = (disc >= 0) & (ts > 0) & (zs >= z0) & (zs <= z1) & (ts < t_best)
            t_best[hit] = ts[hit]
            colour[hit] = ob.bgr
            # top cap
            with np.errstate(divide='ignore', invalid='ignore'):
                tc = (z1 - o[2]) / d[..., 2]
            px, py = o[0] + tc * d[..., 0] - ob.x, o[1] + tc * d[..., 1] - ob.y
            hit = (tc > 0) & (px * px + py * py <= ob.radius ** 2) & (tc < t_best)
            t_best[hit] = tc[hit]
            colour[hit] = tuple(min(255, int(c * 1.1)) for c in ob.bgr)
        else:
            # Box: slab intersection in the box frame
            L, W = ob.box
            c, s = np.cos(ob.yaw), np.sin(ob.yaw)
            Rb = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
            ob_o = Rb.T @ (o - np.array([ob.x, ob.y, (z0 + z1) / 2]))
            ob_d = d @ Rb                                  # = (Rb.T @ d)
            half = np.array([L / 2, W / 2, ob.height / 2])
            with np.errstate(divide='ignore', invalid='ignore'):
                t1 = (-half - ob_o) / ob_d
                t2 = (half - ob_o) / ob_d
            tmin = np.nanmax(np.minimum(t1, t2), axis=-1)
            tmax = np.nanmin(np.maximum(t1, t2), axis=-1)
            hit = (tmax >= tmin) & (tmin > 0) & (tmin < t_best)
            t_best[hit] = tmin[hit]
            colour[hit] = ob.bgr

    Z = t_best.copy()                                      # cam-z = t because d has cam-z 1
    if noise_mm > 0:
        rng = rng or np.random.default_rng(0)
        with np.errstate(invalid='ignore'):
            Z = Z + rng.normal(0, noise_mm / 1000.0, Z.shape) * (Z / 0.5) ** 2
    depth = np.where(np.isfinite(Z) & (Z >= min_range) & (Z <= max_range), np.round(Z * 1000.0), 0).astype(np.uint16)
    return colour, depth


class SimArm:
    """Ideal position-controlled arm."""

    def __init__(self, phi0):
        self.phi = np.array(phi0, dtype=float)
        self.gripper = 'open'
        self.grip_log = []

    def command(self, phi, gripper=None):
        if phi is not None:
            self.phi = np.array(phi, dtype=float)
        if gripper is not None:
            self.gripper = gripper
            self.grip_log.append((gripper, self.phi.copy()))
