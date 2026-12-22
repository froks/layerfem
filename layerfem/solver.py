"""Linear-elastic FEM on the voxel grid, and strength evaluation per strand."""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pyamg
import scipy.sparse as sp
from numba import njit, prange
from scipy import ndimage

from .gcode import Toolpath
from .material import Material, angular_basis
from .voxel import Grid

CHUNK = 8192
NODES = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                  [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]])
MODES = ["strand breaks", "strands separate", "layers separate", "crushing"]


class AnalysisError(ValueError):
    """A problem the user can fix; the message is shown to them."""


def strain_matrix(xi, size) -> np.ndarray:
    """(6,33) strain-displacement matrix at xi in [-1,1]^3 of a box element.

    Columns 0-23 are the nodal displacements, 24-32 the internal bending modes
    (Wilson/Taylor), which let a single element through the thickness bend
    without locking. That matters here: printed walls are often one voxel thick.
    """
    s = NODES * 2 - 1
    g = np.empty((11, 3))
    for d in range(3):
        a, b = (d + 1) % 3, (d + 2) % 3
        g[:8, d] = s[:, d] * (1 + s[:, a] * xi[a]) * (1 + s[:, b] * xi[b]) / 8 * 2 / size[d]
    g[8:] = np.diag(-2 * np.asarray(xi) * 2 / size)
    b = np.zeros((6, 33))
    for i, (x, y, z) in enumerate(g):
        b[:, 3 * i:3 * i + 3] = [[x, 0, 0], [0, y, 0], [0, 0, z], [0, z, y], [z, 0, x], [y, x, 0]]
    return b


def stiffness_kernel(size) -> np.ndarray:
    """(36, 33*33): maps a flattened elasticity matrix to an element stiffness."""
    k = np.zeros((6, 6, 33, 33))
    for xi in (NODES * 2 - 1) / np.sqrt(3):
        b = strain_matrix(xi, size)
        k += np.einsum("ia,jb->ijab", b, b)
    return k.reshape(36, -1) * np.prod(size) / 8


def solid_weight(fill):
    """0 = free-standing walls, 1 = dense plastic.

    The quadratic ramp makes the stiffness across isolated walls scale with
    fill^3, the classic result for bending-dominated cellular solids.
    """
    return np.minimum(1.0, (fill / 0.9) ** 2)


def elasticity(fill, moments, material: Material) -> np.ndarray:
    """(n,36) homogenised stiffness of voxels."""
    trig = np.concatenate([np.ones((len(fill), 1)), moments], 1)
    w = solid_weight(fill)[:, None]
    return fill[:, None] * (w * (trig @ angular_basis(material.solid()))
                            + (1 - w) * (trig @ angular_basis(material.wall())))


@njit(cache=True)
def _assemble(ke, conn, slots, data):
    for e in range(len(conn)):
        for a in range(8):
            row = conn[e, a]
            for b in range(8):
                s = slots[a, b]
                for i in range(3):
                    for j in range(3):
                        data[row, s, i, j] += ke[e, 3 * a + i, 3 * b + j]


@njit(parallel=True, cache=True)
def _strand_state(mid, ct, st, elem_of, origin, size, b_nodes, ue, alpha, fill_w, solid, wall):
    """Stress in the strand frame at the middle of each strand piece."""
    n = len(mid)
    out = np.full((n, 6), np.nan)
    for i in prange(n):
        ijk = (mid[i] - origin) / size
        ix, iy, iz = int(ijk[0]), int(ijk[1]), int(ijk[2])
        if not (0 <= ix < elem_of.shape[0] and 0 <= iy < elem_of.shape[1] and 0 <= iz < elem_of.shape[2]):
            continue
        e = elem_of[ix, iy, iz]
        if e < 0:
            continue
        x = np.array([2 * (ijk[0] - ix) - 1, 2 * (ijk[1] - iy) - 1, 2 * (ijk[2] - iz) - 1])
        grad = np.zeros((3, 3))  # du_c / dx_d
        for d in range(3):
            a, b = (d + 1) % 3, (d + 2) % 3
            for k in range(8):
                g = b_nodes[k, d] * (1 + b_nodes[k, a] * x[a]) * (1 + b_nodes[k, b] * x[b]) / 4 / size[d]
                for c in range(3):
                    grad[c, d] += g * ue[e, 3 * k + c]
            for c in range(3):
                grad[c, d] += -4 * x[d] / size[d] * alpha[e, 3 * d + c]
        exx, eyy, ezz = grad[0, 0], grad[1, 1], grad[2, 2]
        gyz, gxz, gxy = grad[1, 2] + grad[2, 1], grad[0, 2] + grad[2, 0], grad[0, 1] + grad[1, 0]
        c, s = ct[i], st[i]
        local = np.array([
            c * c * exx + s * s * eyy + c * s * gxy,
            s * s * exx + c * c * eyy - c * s * gxy,
            ezz,
            c * gyz - s * gxz,
            s * gyz + c * gxz,
            2 * c * s * (eyy - exx) + (c * c - s * s) * gxy])
        w = fill_w[e]
        for r in range(6):
            v = 0.0
            for q in range(6):
                v += (w * solid[r, q] + (1 - w) * wall[r, q]) * local[q]
            out[i, r] = v
    return out


@dataclass
class Solution:
    displacement: np.ndarray  # (nx+1,ny+1,nz+1,3) mm, NaN where there is no plastic
    stress: np.ndarray        # (n,6) MPa per strand piece in the strand frame
    utilisation: np.ndarray   # (n,) 1.0 = predicted failure
    mode: np.ndarray          # (n,) index into MODES
    info: dict


def evaluate_failure(stress: np.ndarray, m: Material):
    pos = lambda v: np.maximum(v, 0)
    s1, s2, s3, t23, t13, t12 = stress.T
    in_plane_shear = m.bond / np.sqrt(3)
    dev = np.sqrt(0.5 * ((s1 - s2) ** 2 + (s2 - s3) ** 2 + (s3 - s1) ** 2) + 3 * (t23 ** 2 + t13 ** 2 + t12 ** 2))
    pressed = (s1 + s2 + s3) < 0
    modes = np.stack([
        pos(s1) / m.strand,
        np.hypot(pos(s2) / m.bond, t12 / in_plane_shear),
        np.hypot(pos(s3) / m.layer, np.hypot(t13, t23) / m.layer_shear),
        np.where(pressed, dev / m.compression, 0),
    ], 1)
    ok = np.isfinite(modes).all(1)
    util = np.where(ok, np.nan_to_num(modes).max(1), np.nan)
    return util, np.nan_to_num(modes).argmax(1).astype(np.uint8)


def weighted_percentile(values, weights, q):
    order = np.argsort(values)
    cum = np.cumsum(weights[order])
    return float(values[order][min(np.searchsorted(cum, q * cum[-1]), len(order) - 1)])


def solve(grid: Grid, pieces: Toolpath, material: Material, fixed_faces, loads) -> Solution:
    """fixed_faces: (k,4,3) node indices of held faces.
    loads: list of (faces (k,4,3), total force vector in N).
    """
    t0 = time.perf_counter()
    if not len(fixed_faces):
        raise AnalysisError("Mark at least one surface as fixed, so the part has something to push against.")
    if not loads or not any(np.any(np.asarray(f)) for _, f in loads):
        raise AnalysisError("Add at least one force.")

    node_shape = np.array(grid.shape) + 1
    flat = lambda ijk: np.ravel_multi_index(np.moveaxis(np.asarray(ijk), -1, 0), node_shape)

    # Only plastic that is connected to a support can carry load.
    labels, _ = ndimage.label(grid.active)
    cells = np.argwhere(grid.active)
    cell_nodes = flat(cells[:, None] + NODES)
    cell_label = labels[tuple(cells.T)]
    is_fixed = np.zeros(node_shape.prod(), bool)
    is_fixed[flat(fixed_faces)] = True
    held = np.unique(cell_label[is_fixed[cell_nodes].sum(1) >= 4])
    keep = np.isin(cell_label, held)
    dropped = 1 - grid.fill[tuple(cells[keep].T)].sum() / grid.fill[grid.active].sum()
    cells, cell_nodes = cells[keep], cell_nodes[keep]
    ne = len(cells)

    # Compact numbering of the free nodes.
    used = np.zeros(node_shape.prod(), bool)
    used[cell_nodes] = True
    force = np.zeros((node_shape.prod(), 3))
    for faces, f in loads:
        if not len(faces):
            raise AnalysisError("One of the forces has no surface. Click the part to choose where it acts.")
        ids = flat(faces)
        if not used[ids].all():
            raise AnalysisError("A force acts on a piece that is not connected to any fixed surface.")
        # Faces differ in area (voxels need not be cubes): share the load by area.
        pts = np.asarray(faces) * grid.size
        area = np.linalg.norm(np.cross(pts[:, 1] - pts[:, 0], pts[:, 3] - pts[:, 0]), axis=1)
        share = np.repeat(area / area.sum() / 4, 4)[:, None] * np.asarray(f, float)
        np.add.at(force, ids.ravel(), share)
    if not force[~is_fixed].any():
        raise AnalysisError("Every force acts on a fixed surface, so nothing would move. Load a different spot.")

    all_nodes = np.flatnonzero(used)
    number = np.full(node_shape.prod(), -1)
    number[all_nodes] = np.arange(len(all_nodes))
    conn = number[cell_nodes]

    fill = grid.fill[tuple(cells.T)]
    C = elasticity(fill, grid.moments[tuple(cells.T)], material)
    kernel = stiffness_kernel(grid.size)

    offset = lambda d: ((d[..., 0] + 1) * 9 + (d[..., 1] + 1) * 3 + d[..., 2] + 1)
    slots = offset(NODES[None, :] - NODES[:, None])
    data = np.zeros((len(all_nodes), 27, 3, 3))
    recover = np.empty((ne, 9, 24))
    for i in range(0, ne, CHUNK):
        k = (C[i:i + CHUNK] @ kernel).reshape(-1, 33, 33)
        recover[i:i + CHUNK] = -np.linalg.solve(k[:, 24:, 24:], k[:, 24:, :24])
        ke = k[:, :24, :24] + k[:, :24, 24:] @ recover[i:i + CHUNK]
        _assemble(ke, conn[i:i + CHUNK], slots, data)

    # 27-point stencil -> block sparse matrix, leaving fixed nodes out.
    free = ~is_fixed[all_nodes]
    free_no = np.where(free, np.cumsum(free) - 1, -1)
    ijk = np.stack(np.unravel_index(all_nodes, node_shape), 1)
    shifts = np.array([[a, b, c] for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)])
    cols = np.full((len(all_nodes), 27), -1)
    for s, d in enumerate(shifts):
        q = ijk + d
        inside = ((q >= 0) & (q < node_shape)).all(1)
        j = number[flat(q[inside])]
        cols[inside, s] = np.where(j >= 0, free_no[j], -1)
    cols[~free] = -1
    present = (cols >= 0) & (data != 0).any((2, 3))
    n = int(free.sum())
    indptr = np.concatenate([[0], np.cumsum(present[free].sum(1))])
    A = sp.bsr_matrix((data[present], cols[present].astype(np.int32), indptr.astype(np.int32)), shape=(3 * n, 3 * n))
    del data

    # Rigid-body motions as near-nullspace make multigrid effective for elasticity.
    x = (ijk[free] * grid.size)
    x = x - x.mean(0)
    x = x / max(np.abs(x).max(), 1e-9)
    rbm = np.zeros((n, 3, 6))
    rbm[:, [0, 1, 2], [0, 1, 2]] = 1
    rbm[:, 1, 3], rbm[:, 2, 3] = -x[:, 2], x[:, 1]
    rbm[:, 0, 4], rbm[:, 2, 4] = x[:, 2], -x[:, 0]
    rbm[:, 0, 5], rbm[:, 1, 5] = -x[:, 1], x[:, 0]
    b = force[all_nodes[free]].ravel()
    ml = pyamg.smoothed_aggregation_solver(
        A, B=rbm.reshape(-1, 6), strength=("symmetric", {"theta": 0.0}),
        smooth=("jacobi", {"omega": 4 / 3}), max_coarse=300,
        presmoother=("block_gauss_seidel", {"sweep": "symmetric"}),
        postsmoother=("block_gauss_seidel", {"sweep": "symmetric"}))
    history: list[float] = []
    u_free = ml.solve(b, tol=1e-7, maxiter=400, accel="cg", residuals=history)
    residual = float(np.linalg.norm(b - A @ u_free) / np.linalg.norm(b))
    if not np.isfinite(residual) or residual > 1e-4:
        raise AnalysisError("The solver did not converge. The fixed area may be too small to hold the part; "
                            "enlarge it or use a smaller element size.")

    u = np.zeros((len(all_nodes), 3))
    u[free] = u_free.reshape(-1, 3)
    ue = u[conn].reshape(ne, 24)
    alpha = np.einsum("eij,ej->ei", recover, ue)

    elem_of = np.full(grid.shape, -1)
    elem_of[tuple(cells.T)] = np.arange(ne)
    d = pieces.p1 - pieces.p0
    length = np.hypot(d[:, 0], d[:, 1])
    mid = (pieces.p0 + pieces.p1) / 2
    mid[:, 2] -= pieces.height / 2
    stress = _strand_state(mid, d[:, 0] / length, d[:, 1] / length, elem_of, grid.origin, grid.size,
                           (NODES * 2 - 1).astype(float), ue, alpha, solid_weight(fill),
                           material.solid(), material.wall())
    util, mode = evaluate_failure(stress, material)

    field = np.full((node_shape.prod(), 3), np.nan)
    field[all_nodes] = u
    ok = np.isfinite(util)
    if not ok.any():
        raise AnalysisError("No strand lies inside the loaded body. Try a smaller element size.")
    peak = weighted_percentile(util[ok], pieces.volume[ok], 0.999)
    worst = np.flatnonzero(ok & (util >= peak * (1 - 1e-9)))
    votes = np.bincount(mode[worst], weights=pieces.volume[worst], minlength=len(MODES))
    centre = np.average(mid[worst], axis=0, weights=util[worst] * pieces.volume[worst])
    hot = worst[np.argmin(np.linalg.norm(mid[worst] - centre, axis=1))]
    info = {
        "elements": ne, "dof": 3 * n, "iterations": len(history) - 1, "residual": residual,
        "seconds": round(time.perf_counter() - t0, 2),
        "peak": peak, "peak_absolute": float(util[ok].max()),
        "safety": 1 / peak if peak > 0 else None,
        "mode": MODES[int(votes.argmax())], "hotspot": mid[hot].tolist(),
        "max_displacement": float(np.linalg.norm(u, axis=1).max()),
        "dropped_fraction": float(dropped),
    }
    return Solution(field.reshape(*node_shape, 3), stress, util, mode, info)


def sample_displacement(grid: Grid, field: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Trilinear interpolation, ignoring nodes without plastic."""
    g = (points - grid.origin) / grid.size
    base = np.clip(np.floor(g).astype(int), 0, np.array(grid.shape) - 1)
    f = np.clip(g - base, 0, 1)
    total, weight = np.zeros_like(points), np.zeros(len(points))
    for c in NODES:
        w = np.prod(np.where(c, f, 1 - f), axis=1)
        v = field[tuple((base + c).T)]
        good = np.isfinite(v[:, 0])
        total[good] += w[good, None] * v[good]
        weight[good] += w[good]
    out = np.zeros_like(points)
    some = weight > 1e-9
    out[some] = total[some] / weight[some, None]
    return out
