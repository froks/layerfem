import math

import numpy as np
import pytest

from layerfem import gcode
from helpers import solid_box


def total_length(tp):
    return np.linalg.norm(tp.p1 - tp.p0, axis=1).sum()


def test_volume_of_a_solid_box():
    tp = gcode.parse(solid_box(10, 4, 2))
    assert tp.volume.sum() == pytest.approx(80, rel=1e-4)


def test_absolute_and_relative_extrusion_agree():
    rel = gcode.parse("M83\nG1 Z0.2\nG1 X10 E1\nG1 E-2\nG1 X20\nG1 E2\nG1 X30 E1")
    abs_ = gcode.parse("M82\nG92 E0\nG1 Z0.2\nG1 X10 E1\nG1 E-1\nG1 X20\nG1 E1\nG1 X30 E2")
    assert len(rel) == len(abs_) == 2
    np.testing.assert_allclose(rel.volume, abs_.volume)
    np.testing.assert_allclose(abs_.p0[1], [20, 0, 0.2])


@pytest.mark.parametrize("code,angle", [("G3", math.pi / 2), ("G2", 3 * math.pi / 2)])
@pytest.mark.parametrize("centre", ["I-10 J0", "R"])
def test_arcs(code, angle, centre):
    if centre == "R":
        centre = "R10" if angle < math.pi else "R-10"
    tp = gcode.parse(f"M83\nG0 X10 Y0 Z0.2\n{code} X0 Y10 {centre} E1")
    assert total_length(tp) == pytest.approx(10 * angle, rel=5e-3)
    np.testing.assert_allclose(np.hypot(tp.p1[:, 0], tp.p1[:, 1]), 10, atol=1e-6)
    assert tp.volume.sum() == pytest.approx(math.pi / 4 * 1.75 ** 2)


def test_feature_names_across_slicers():
    expected = {"Outer wall": gcode.OUTER, "External perimeter": gcode.OUTER, "WALL-OUTER": gcode.OUTER,
                "Inner wall": gcode.INNER, "Perimeter": gcode.INNER, "WALL-INNER": gcode.INNER,
                "Sparse infill": gcode.SPARSE, "Internal infill": gcode.SPARSE, "FILL": gcode.SPARSE,
                "Internal solid infill": gcode.SOLID, "Support interface": gcode.SUPPORT,
                "Custom": gcode.CUSTOM, "Skirt/Brim": gcode.SKIRT, "Internal Bridge": gcode.BRIDGE}
    assert {k: gcode.classify(k) for k in expected} == expected


def test_non_structural_material_is_ignored():
    tp = gcode.parse("M83\n;TYPE:Custom\nG1 X50 Z0.2 E5\n;TYPE:Outer wall\nG1 X60 E1\n;TYPE:Support\nG1 X70 E1")
    assert len(tp) == 3 and len(tp.structural()) == 1


def test_layer_height_is_inferred_without_comments():
    tp = gcode.parse("M83\nG0 Z0.3\nG1 X10 E1\nG0 Z0.5\nG1 X0 E1\nG0 Z0.7\nG1 X10 E1")
    np.testing.assert_allclose(tp.height, [0.3, 0.2, 0.2])


def test_no_extrusion_is_an_error():
    with pytest.raises(ValueError, match="No extrusion"):
        gcode.parse("G1 X10")


def test_g90_does_not_change_the_extruder_mode():
    tp = gcode.parse("M83\nG90\nG1 X10 Z0.2 E1\nG1 X20 E1")
    assert len(tp) == 2
