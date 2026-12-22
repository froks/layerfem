"""G-code -> extruded strands.

Understands the comment dialects of Orca-family slicers (AnycubicSlicerNext,
OrcaSlicer, Bambu Studio), PrusaSlicer-family slicers and Cura. Files without
comments still work; width and height are then inferred from flow and Z moves.
"""
from __future__ import annotations

import io
import math
import re
import zipfile
from dataclasses import dataclass, field

import numpy as np

# Feature classes. Everything in NON_STRUCTURAL is ignored by the analysis.
FEATURES = ["other", "outer wall", "inner wall", "solid infill", "sparse infill",
            "top/bottom", "bridge", "gap fill", "support", "skirt/brim", "custom"]
OTHER, OUTER, INNER, SOLID, SPARSE, SKIN, BRIDGE, GAP, SUPPORT, SKIRT, CUSTOM = range(11)
NON_STRUCTURAL = (SUPPORT, SKIRT, CUSTOM)

_FEATURE_RULES = [  # first match wins, on the lower-cased TYPE comment
    ("support", SUPPORT), ("skirt", SKIRT), ("brim", SKIRT),
    ("custom", CUSTOM), ("prime", CUSTOM), ("wipe", CUSTOM), ("purge", CUSTOM),
    ("bridge", BRIDGE), ("gap", GAP),
    ("external perimeter", OUTER), ("outer", OUTER), ("overhang", OUTER),
    ("perimeter", INNER), ("inner", INNER),
    ("top", SKIN), ("bottom", SKIN), ("skin", SKIN), ("ironing", SKIN),
    ("solid", SOLID), ("infill", SPARSE), ("fill", SPARSE),
]
ARC_TOLERANCE = 0.02  # mm, chord deviation when flattening G2/G3


@dataclass
class Toolpath:
    p0: np.ndarray       # (n,3) strand start; z is the TOP of the strand
    p1: np.ndarray       # (n,3) strand end
    width: np.ndarray    # (n,)
    height: np.ndarray   # (n,)
    volume: np.ndarray   # (n,) mm^3 of plastic
    feature: np.ndarray  # (n,) uint8 index into FEATURES
    meta: dict = field(default_factory=dict)

    def __len__(self):
        return len(self.p0)

    def select(self, mask) -> "Toolpath":
        return Toolpath(self.p0[mask], self.p1[mask], self.width[mask], self.height[mask],
                        self.volume[mask], self.feature[mask], self.meta)

    def structural(self) -> "Toolpath":
        return self.select(~np.isin(self.feature, NON_STRUCTURAL))


def classify(name: str) -> int:
    name = name.lower()
    for key, feature in _FEATURE_RULES:
        if key in name:
            return feature
    if "wall" in name:
        return INNER
    return OTHER


def read_text(data: bytes) -> str:
    """Decode an upload: plain G-code or a sliced .gcode.3mf archive."""
    if data[:4] == b"PK\x03\x04":
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            plates = sorted(n for n in z.namelist() if n.lower().endswith(".gcode"))
            if not plates:
                raise ValueError("This 3MF is not sliced. Export the G-code (or sliced plate) instead.")
            data = z.read(plates[0])
    elif data[:4] == b"GCDE":
        raise ValueError("Binary G-code (.bgcode) is not supported. Turn off binary G-code in the slicer.")
    return data.decode("utf-8", errors="replace")


_WORD = re.compile(r"([XYZEIJR])\s*([-+]?(?:\d+\.?\d*|\.\d+))")
_MOVE = re.compile(r"\s*(?:N\d+\s+)?G0*([0-3])(?!\d)(.*)")
_CONFIG = re.compile(r";\s*([a-z_]+)\s*=\s*(.*)")
_CONFIG_KEYS = {"filament_type", "filament_diameter", "layer_height", "sparse_infill_density",
                "sparse_infill_pattern", "fill_density", "fill_pattern", "wall_loops",
                "perimeters", "nozzle_diameter"}


def _arc_points(x0, y0, x1, y1, words, clockwise):
    """Flatten an arc into points after the start point (start excluded)."""
    if "R" in words:
        r = words["R"]
        dx, dy = x1 - x0, y1 - y0
        d = math.hypot(dx, dy)
        if d == 0:
            return [(x1, y1)]
        h = math.sqrt(max(r * r - d * d / 4, 0.0))
        if clockwise == (r > 0):
            h = -h
        cx, cy = (x0 + x1) / 2 - h * dy / d, (y0 + y1) / 2 + h * dx / d
    else:
        cx, cy = x0 + words.get("I", 0.0), y0 + words.get("J", 0.0)
    radius = math.hypot(x0 - cx, y0 - cy)
    if radius < 1e-6:
        return [(x1, y1)]
    a0, a1 = math.atan2(y0 - cy, x0 - cx), math.atan2(y1 - cy, x1 - cx)
    sweep = a1 - a0
    if clockwise:
        while sweep >= -1e-9:
            sweep -= 2 * math.pi
    else:
        while sweep <= 1e-9:
            sweep += 2 * math.pi
    step = 2 * math.acos(max(1 - ARC_TOLERANCE / radius, 0.0))
    n = max(1, math.ceil(abs(sweep) / step))
    pts = [(cx + radius * math.cos(a0 + sweep * i / n), cy + radius * math.sin(a0 + sweep * i / n))
           for i in range(1, n)]
    return pts + [(x1, y1)]


def parse(text: str) -> Toolpath:
    x = y = z = e = 0.0
    absolute = True
    e_absolute = True
    width = height = 0.0
    feature = OTHER
    config: dict[str, str] = {}
    rows: list[tuple] = []  # x0 y0 z0 x1 y1 z1 width height dE feature
    move = _MOVE.match
    find = _WORD.findall

    for line in text.splitlines():
        c = line[:1]
        if c == ";":
            if line.startswith(";TYPE:"):
                feature = classify(line[6:])
            elif line.startswith("; FEATURE:"):
                feature = classify(line[10:])
            elif line.startswith(";WIDTH:"):
                width = float(line[7:])
            elif line.startswith("; LINE_WIDTH:"):
                width = float(line[13:])
            elif line.startswith(";HEIGHT:"):
                height = float(line[8:])
            elif line.startswith("; LAYER_HEIGHT:"):
                height = float(line[15:])
            else:
                m = _CONFIG.match(line)
                if m and m[1] in _CONFIG_KEYS:
                    config[m[1]] = m[2].strip()
            continue
        if not c:
            continue
        m = move(line)
        if m:
            code = m[1]
            words = {k: float(v) for k, v in find(m[2].split(";", 1)[0].upper())}
            if absolute:
                nx, ny, nz = words.get("X", x), words.get("Y", y), words.get("Z", z)
            else:
                nx = x + words.get("X", 0.0)
                ny = y + words.get("Y", 0.0)
                nz = z + words.get("Z", 0.0)
            de = 0.0
            if "E" in words:
                de = words["E"] - e if e_absolute else words["E"]
                e += de
            if de > 0:
                if code in "23":
                    pts = _arc_points(x, y, nx, ny, words, code == "2")
                    lengths = []
                    px, py = x, y
                    for qx, qy in pts:
                        lengths.append(math.hypot(qx - px, qy - py))
                        px, py = qx, qy
                    total = sum(lengths) or 1.0
                    px, py, pz, done = x, y, z, 0.0
                    for (qx, qy), seg in zip(pts, lengths):
                        done += seg
                        qz = z + (nz - z) * done / total
                        rows.append((px, py, pz, qx, qy, qz, width, height, de * seg / total, feature))
                        px, py, pz = qx, qy, qz
                elif nx != x or ny != y:
                    rows.append((x, y, z, nx, ny, nz, width, height, de, feature))
            x, y, z = nx, ny, nz
            continue
        word = line.split(";", 1)[0].split()
        if not word:
            continue
        code = word[0].upper()
        # As in slicers and Klipper, G90/G91 leave the extruder mode to M82/M83.
        if code == "G90":
            absolute = True
        elif code == "G91":
            absolute = False
        elif code == "M82":
            e_absolute = True
        elif code == "M83":
            e_absolute = False
        elif code == "G92":
            words = {k: float(v) for k, v in find(line.split(";", 1)[0].upper())}
            x, y, z, e = (words.get(k, old) for k, old in zip("XYZE", (x, y, z, e)))

    if not rows:
        raise ValueError("No extrusion moves found. Is this a sliced G-code file?")
    a = np.array(rows, dtype=np.float64)
    a = a[np.hypot(a[:, 3] - a[:, 0], a[:, 4] - a[:, 1]) > 1e-4]
    if not len(a):
        raise ValueError("No extrusion moves found. Is this a sliced G-code file?")
    return _finish(a, config)


def _finish(a: np.ndarray, config: dict) -> Toolpath:
    try:
        diameter = float(re.split("[,;]", config.get("filament_diameter", "1.75"))[0])
    except ValueError:
        diameter = 1.75
    length = np.hypot(a[:, 3] - a[:, 0], a[:, 4] - a[:, 1])
    volume = a[:, 8] * math.pi / 4 * diameter ** 2
    feature = a[:, 9].astype(np.uint8)
    height = a[:, 7].copy()

    missing = height <= 0
    if missing.any():
        # Layer height = distance to the next lower printed Z.
        z = np.round(a[:, 5], 3)
        levels = np.unique(z)
        gaps = np.diff(levels, prepend=0.0)
        typical = np.median(gaps[gaps > 0.02]) if (gaps > 0.02).any() else 0.2
        gaps = np.where((gaps > 0.02) & (gaps < 1.5), gaps, typical)
        height[missing] = gaps[np.searchsorted(levels, z)][missing]
    width = a[:, 6].copy()
    missing = width <= 0
    width[missing] = np.clip(volume / (length * height), 0.1, 2.0)[missing]

    config["filament_type"] = re.split("[,;]", config.get("filament_type", ""))[0].strip('" ')
    return Toolpath(a[:, 0:3], a[:, 3:6], width, height, volume, feature, config)
