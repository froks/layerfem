"""Checks against closed-form beam theory."""
from dataclasses import replace

import numpy as np
import pytest

from layerfem import gcode
from layerfem.material import PRESETS, Material, angular_basis, strain_rotation
from layerfem.solver import AnalysisError, solve
from layerfem.voxel import FACES, voxelize
from helpers import solid_box

ISO = Material(2000, 2000, 2000, 50, 50, 50, 50, 50, nu=0.3)


def faces_at(grid, axis, side):
    """Node indices of the surface faces on one end of the part."""
    cells, kinds, _, _ = grid.surface()
    end = grid.shape[axis] - 1 if side else 0
    kind = 2 * axis + side
    sel = (kinds == kind) & (cells[:, axis] == end)
    return cells[sel][:, None] + np.array(FACES[kind][2])


def run(box, material, h, axis, force, **kw):
    tp = gcode.parse(solid_box(*box, **kw)).structural()
    grid = voxelize(tp, h)
    return grid, solve(grid, tp, material, faces_at(grid, axis, 0), [(faces_at(grid, axis, 1), force)])


def tip(sol, axis, comp):
    return np.nanmean(np.take(sol.displacement, -1, axis=axis)[..., comp])


def test_voxels_conserve_volume():
    grid = voxelize(gcode.parse(solid_box(20, 4, 4)), 1.0)
    assert grid.fill.sum() * grid.size.prod() == pytest.approx(320, rel=1e-3)
    assert grid.fill[grid.active].min() > 0.98


@pytest.mark.parametrize("h", [2.0, 1.0])
def test_isotropic_cantilever_deflection(h):
    """Timoshenko: F L^3 / 3EI + F L / kGA. h=2 is two elements through the thickness."""
    grid, sol = run((40, 4, 4), ISO, h, 0, [0, 0, -10])
    inertia, shear_mod = 4 ** 4 / 12, 2000 / 2.6
    expected = 10 * 40 ** 3 / (3 * 2000 * inertia) + 10 * 40 / (5 / 6 * shear_mod * 16)
    assert -tip(sol, 0, 2) == pytest.approx(expected, rel=0.03)


def test_one_element_thick_plate_bends_without_locking():
    grid, sol = run((40, 8, 1), ISO, 1.0, 0, [0, 0, -1])
    assert grid.shape[2] == 1
    expected = 40 ** 3 / (3 * 2000 * 8 / 12)
    assert -tip(sol, 0, 2) == pytest.approx(expected, rel=0.06)


def test_bending_stress():
    tp = gcode.parse(solid_box(40, 4, 4)).structural()
    # Short pieces, so that stress is sampled along the length.
    from layerfem.model import split
    tp = split(tp, 1.0)
    grid = voxelize(tp, 1.0)
    sol = solve(grid, tp, ISO, faces_at(grid, 0, 0), [(faces_at(grid, 0, 1), [0, 0, -10])])
    mid = (tp.p0 + tp.p1) / 2
    z = mid[:, 2] - 0.1 - 2
    sel = (np.abs(mid[:, 0] - 20.5) < 0.1) & (np.abs(z) > 1.5)
    expected = 10 * (40 - mid[sel, 0]) * z[sel] / (4 ** 4 / 12)
    np.testing.assert_allclose(sol.stress[sel, 0], expected, rtol=0.05)


@pytest.mark.parametrize("along,modulus", [("x", 3000), ("y", 2700)])
def test_pulling_along_and_across_strands(along, modulus):
    grid, sol = run((40, 4, 4), replace(PRESETS["PLA"]), 1.0, 0, [100, 0, 0], along=along)
    assert tip(sol, 0, 0) == pytest.approx(100 * 40 / (modulus * 16), rel=0.02)
    assert sol.info["mode"] == ("strand breaks" if along == "x" else "strands separate")


def test_upright_print_is_weaker_and_fails_between_layers():
    pla = PRESETS["PLA"]
    _, flat = run((30, 4, 4), pla, 1.0, 0, [0, 20, 0])
    _, upright = run((4, 4, 30), pla, 1.0, 2, [0, 20, 0], alternate=True)
    assert upright.info["mode"] == "layers separate"
    assert upright.info["safety"] < 0.8 * flat.info["safety"]


def test_response_is_linear_in_force():
    _, a = run((20, 4, 4), PRESETS["PLA"], 1.0, 0, [0, 0, -10])
    _, b = run((20, 4, 4), PRESETS["PLA"], 1.0, 0, [0, 0, -30])
    assert a.info["safety"] == pytest.approx(3 * b.info["safety"], rel=1e-3)


def test_angular_basis_reproduces_rotation():
    for c in (PRESETS["PLA-CF"].solid(), PRESETS["PLA-CF"].wall()):
        t = 0.7
        T = strain_rotation(t)
        trig = np.array([1, np.cos(2 * t), np.sin(2 * t), np.cos(4 * t), np.sin(4 * t)])
        np.testing.assert_allclose((trig @ angular_basis(c)).reshape(6, 6), T.T @ c @ T, atol=1e-8)


def test_unsupported_and_unloaded_parts_are_reported():
    tp = gcode.parse(solid_box(10, 4, 4))
    grid = voxelize(tp, 1.0)
    end = faces_at(grid, 0, 1)
    with pytest.raises(AnalysisError, match="fixed"):
        solve(grid, tp, ISO, np.empty((0, 4, 3), int), [(end, [1, 0, 0])])
    with pytest.raises(AnalysisError, match="force"):
        solve(grid, tp, ISO, end, [])
