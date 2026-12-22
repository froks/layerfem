"""Strands -> voxel grid with fill fraction and strand-direction statistics."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy import ndimage

from .gcode import Toolpath

MIN_FILL = 0.04          # voxels with less plastic than this are dropped
TARGET_ELEMENTS = 80_000
MAX_ELEMENTS = 400_000
MAX_CELLS = 40_000_000

# Outward faces as (axis, side, four corner offsets, counter-clockwise from outside)
FACES = [
    (0, 0, [(0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0)]),
    (0, 1, [(1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1)]),
    (1, 0, [(0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)]),
    (1, 1, [(0, 1, 0), (0, 1, 1), (1, 1, 1), (1, 1, 0)]),
    (2, 0, [(0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 0)]),
    (2, 1, [(0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]),
]


@dataclass
class Grid:
    origin: np.ndarray    # (3,)
    size: np.ndarray      # (3,) voxel edge lengths
    shape: tuple          # cells per axis
    fill: np.ndarray      # (nx,ny,nz) 0..1
    moments: np.ndarray   # (nx,ny,nz,4) volume-averaged cos2t sin2t cos4t sin4t
    active: np.ndarray    # (nx,ny,nz) bool

    def surface(self):
        """Faces reachable from outside: (cells (n,3), face kind (n,), corners (n,4,3), normals (n,3))."""
        void = ndimage.label(np.pad(~self.active, 1, constant_values=True))[0]
        outside = void == void[0, 0, 0]
        blurred = ndimage.gaussian_filter(np.pad(self.fill * self.active, 1), 1.2)
        grad = np.stack(np.gradient(blurred, *self.size), -1)
        cells, kinds, corners, normals = [], [], [], []
        for k, (axis, side, offsets) in enumerate(FACES):
            neighbour = np.roll(outside, -1 if side else 1, axis)[1:-1, 1:-1, 1:-1]
            c = np.argwhere(self.active & neighbour)
            cells.append(c)
            kinds.append(np.full(len(c), k))
            corners.append(self.origin + (c[:, None] + np.array(offsets)) * self.size)
            n = -grad[c[:, 0] + 1, c[:, 1] + 1, c[:, 2] + 1]
            n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
            flat = np.zeros(3)
            flat[axis] = 1 if side else -1
            # Where the smoothed normal contradicts the face, trust the face.
            bad = n @ flat < 0.3
            n[bad] = flat
            normals.append(n)
        return tuple(np.concatenate(v) for v in (cells, kinds, corners, normals))


@njit(cache=True)
def _deposit(p0, p1, width, height, volume, origin, size, acc):
    nx, ny, nz = acc.shape[:3]
    step = min(size[0], size[1]) / 3
    for i in range(len(p0)):
        dx, dy = p1[i, 0] - p0[i, 0], p1[i, 1] - p0[i, 1]
        length = math.hypot(dx, dy)
        ux, uy = dx / length, dy / length
        c2, s2 = ux * ux - uy * uy, 2 * ux * uy
        c4, s4 = c2 * c2 - s2 * s2, 2 * c2 * s2
        n = max(1, int(math.ceil(length / step)))
        m = 2 * max(2, int(math.ceil(1.5 * width[i] / step)))  # fine and even: avoids moire
        q = max(2, int(math.ceil(3 * height[i] / size[2])))
        v = volume[i] / (n * m * q)
        for a in range(n):
            t = (a + 0.5) / n
            cx, cy = p0[i, 0] + t * dx, p0[i, 1] + t * dy
            top = p0[i, 2] + t * (p1[i, 2] - p0[i, 2])
            for b in range(m):
                off = ((b + 0.5) / m - 0.5) * width[i]
                ix = int((cx - uy * off - origin[0]) / size[0])
                iy = int((cy + ux * off - origin[1]) / size[1])
                for c in range(q):
                    iz = int((top - (c + 0.5) / q * height[i] - origin[2]) / size[2])
                    if 0 <= ix < nx and 0 <= iy < ny and 0 <= iz < nz:
                        cell = acc[ix, iy, iz]
                        cell[0] += v
                        cell[1] += v * c2
                        cell[2] += v * s2
                        cell[3] += v * c4
                        cell[4] += v * s4


def bounds(tp: Toolpath):
    d = tp.p1[:, :2] - tp.p0[:, :2]
    d = d / np.linalg.norm(d, axis=1, keepdims=True)
    r = np.abs(d[:, ::-1]) * tp.width[:, None] / 2  # strands have width, but end where they end
    xy = np.concatenate([tp.p0[:, :2] - r, tp.p1[:, :2] - r, tp.p0[:, :2] + r, tp.p1[:, :2] + r])
    top = np.concatenate([tp.p0[:, 2], tp.p1[:, 2]])
    bottom = np.concatenate([tp.p0[:, 2] - tp.height, tp.p1[:, 2] - tp.height])
    return np.array([*xy.min(0), bottom.min()]), np.array([*xy.max(0), top.max()])


def voxelize(tp: Toolpath, h: float | None = None) -> Grid:
    """Build the grid. With h=None the resolution is chosen for a quick solve."""
    lo, hi = bounds(tp)
    layer = float(np.median(tp.height))
    auto = h is None
    if auto:
        h = max(0.4, (tp.volume.sum() / TARGET_ELEMENTS) ** (1 / 3))
    if not 0.2 <= h <= 10:
        raise ValueError("Element size must be between 0.2 and 10 mm.")
    while True:
        dz = max(1, round(h / layer)) * layer
        size = np.array([h, h, dz])
        # Whole cells; centre the part in XY, start at the bed in Z.
        n = np.maximum(1, np.ceil((hi - lo) / size - 1e-3)).astype(int)
        origin = np.array([*((lo + hi - n * size) / 2)[:2], lo[2]])
        if np.prod(n.astype(float)) <= MAX_CELLS:
            acc = np.zeros((*n, 5))
            _deposit(tp.p0, tp.p1, tp.width, tp.height, tp.volume, origin, size, acc)
            raw = acc[..., 0] / size.prod()
            active = raw > MIN_FILL
            count = int(active.sum())
            if count <= (1.4 * TARGET_ELEMENTS if auto else MAX_ELEMENTS):
                break
        elif not auto:
            count = None
        if not auto:
            raise ValueError("That element size gives too many elements for this part. Use a larger one.")
        h *= 1.12
    moments = acc[..., 1:] / np.maximum(acc[..., :1], 1e-12)
    return Grid(origin, size, tuple(int(v) for v in n), np.minimum(raw, 1.0), moments, active)
