"""One loaded print: strands, grid and surface, ready for the UI and the solver."""
from __future__ import annotations

import math

import numpy as np

from . import gcode, voxel
from .gcode import Toolpath

MAX_PIECES = 1_200_000


def split(tp: Toolpath, longest: float) -> Toolpath:
    """Cut long strands into pieces so that stress can vary along them."""
    d = tp.p1 - tp.p0
    n = np.maximum(1, np.ceil(np.hypot(d[:, 0], d[:, 1]) / longest - 1e-6)).astype(int)
    idx = np.repeat(np.arange(len(tp)), n)
    k = np.arange(len(idx)) - np.repeat(np.cumsum(n) - n, n)
    out = tp.select(idx)
    out.p0 = tp.p0[idx] + d[idx] * (k / n[idx])[:, None]
    out.p1 = tp.p0[idx] + d[idx] * ((k + 1) / n[idx])[:, None]
    out.volume = tp.volume[idx] / n[idx]
    return out


class Model:
    def __init__(self, name: str, data: bytes):
        self.name = name
        self.full = gcode.parse(gcode.read_text(data))
        self.toolpath = self.full.structural()
        if not len(self.toolpath):
            raise ValueError("This file contains only supports, skirts or purge lines, no part.")
        self.mesh(None)

    def mesh(self, h: float | None):
        grid = voxel.voxelize(self.toolpath, h)
        self.grid = grid
        self.cells, self.kinds, self.corners, self.normals = grid.surface()
        length = np.hypot(*(self.toolpath.p1 - self.toolpath.p0)[:, :2].T)
        longest = max(1.0, grid.size[0])
        while np.ceil(length / longest).sum() > MAX_PIECES and longest < 50:
            longest *= 1.3
        self.pieces = split(self.toolpath, longest)

    def face_nodes(self, faces) -> np.ndarray:
        faces = np.unique(np.asarray(faces, dtype=np.int64))
        if len(faces) and (faces[0] < 0 or faces[-1] >= len(self.cells)):
            raise ValueError("Selection does not match the current mesh.")
        offsets = np.array([f[2] for f in voxel.FACES])
        return self.cells[faces][:, None] + offsets[self.kinds[faces]]

    def summary(self) -> dict:
        lo, hi = voxel.bounds(self.toolpath)
        meta = self.toolpath.meta
        length = np.hypot(*(self.toolpath.p1 - self.toolpath.p0)[:, :2].T)
        used = np.bincount(self.toolpath.feature, weights=self.toolpath.volume, minlength=len(gcode.FEATURES))
        return {
            "name": self.name, "min": lo.tolist(), "max": hi.tolist(),
            "strands": len(self.toolpath), "length_m": float(length.sum() / 1000),
            "volume_cm3": float(self.toolpath.volume.sum() / 1000),
            "layer_height": float(np.median(self.toolpath.height)),
            "ignored_cm3": float((self.full.volume.sum() - self.toolpath.volume.sum()) / 1000),
            "features": [{"id": i, "name": gcode.FEATURES[i], "share": float(v / used.sum())}
                         for i, v in enumerate(used) if v > 0],
            "filament": meta.get("filament_type", ""),
            "infill": meta.get("sparse_infill_density") or meta.get("fill_density") or "",
            "pattern": meta.get("sparse_infill_pattern") or meta.get("fill_pattern") or "",
            "walls": meta.get("wall_loops") or meta.get("perimeters") or "",
            "element_size": self.grid.size.tolist(), "elements": int(self.grid.active.sum()),
        }
