"""Printed-plastic material model.

A strand is orthotropic in its own frame: 1 = along the strand, 2 = across it
within the layer, 3 = across layers (Z). Voigt order: 11 22 33 23 13 12, with
engineering shear strains.

The presets are typical mid-range values for well-tuned prints, NOT data for a
specific filament. Real strengths vary easily by +-30 % with temperature,
cooling, moisture and brand; print a test coupon for anything that matters.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Material:
    E1: float                # MPa, along the strand
    E2: float                # MPa, across strands in-plane
    E3: float                # MPa, across layers
    strand: float            # MPa, tensile strength along the strand
    bond: float              # MPa, strand-to-strand tensile strength
    layer: float             # MPa, layer-to-layer tensile strength
    layer_shear: float       # MPa, layer-to-layer shear strength
    compression: float       # MPa, compressive yield
    nu: float = 0.36
    density: float = 1.24    # g/cm^3

    def __post_init__(self):
        for name in ("E1", "E2", "E3", "strand", "bond", "layer", "layer_shear", "compression", "density"):
            if not getattr(self, name) > 0:
                raise ValueError(f"Material value '{name}' must be greater than zero.")
        if not 0 <= self.nu < 0.5:
            raise ValueError("Poisson's ratio must be between 0 and 0.5.")
        if np.linalg.eigvalsh(self.compliance()).min() <= 0:
            raise ValueError("These stiffness values are not physically possible together.")

    def compliance(self) -> np.ndarray:
        s = np.zeros((6, 6))
        s[0, 0], s[1, 1], s[2, 2] = 1 / self.E1, 1 / self.E2, 1 / self.E3
        s[0, 1] = s[1, 0] = -self.nu / self.E1
        s[0, 2] = s[2, 0] = -self.nu / self.E1
        s[1, 2] = s[2, 1] = -self.nu / self.E2
        shear = lambda a, b: 2 * (1 + self.nu) / np.sqrt(a * b)
        s[3, 3], s[4, 4], s[5, 5] = shear(self.E2, self.E3), shear(self.E1, self.E3), shear(self.E1, self.E2)
        return s

    def solid(self) -> np.ndarray:
        """Stiffness of a strand embedded in fully dense plastic."""
        return np.linalg.inv(self.compliance())

    def wall(self) -> np.ndarray:
        """Stiffness of a free-standing stack of strands (an infill wall).

        It carries load in its own plane (1-3); with nothing beside it, it has
        no membrane stiffness across its thickness.
        """
        keep = [0, 2, 4]
        c = np.zeros((6, 6))
        c[np.ix_(keep, keep)] = np.linalg.inv(self.compliance()[np.ix_(keep, keep)])
        return c


PRESETS = {
    "PLA":  Material(3000, 2700, 2500, 50, 38, 28, 22, 65, density=1.24),
    "PETG": Material(1900, 1750, 1650, 45, 36, 28, 22, 50, 0.38, 1.27),
    "ABS":  Material(2000, 1800, 1600, 36, 27, 18, 16, 45, 0.36, 1.04),
    "ASA":  Material(2000, 1800, 1600, 40, 30, 20, 17, 48, 0.36, 1.07),
    "PC":   Material(2200, 2000, 1850, 58, 45, 32, 27, 65, 0.37, 1.20),
    "PA":   Material(1500, 1350, 1200, 45, 37, 30, 25, 45, 0.39, 1.12),
    "PLA-CF": Material(5500, 3600, 2800, 50, 33, 22, 18, 65, 0.36, 1.27),
    "TPU":  Material(60, 55, 50, 30, 24, 18, 14, 25, 0.45, 1.21),
}


def match_preset(filament_type: str) -> str:
    t = filament_type.upper()
    if "PLA" in t and "CF" in t:
        return "PLA-CF"
    for key in ("PETG", "TPU", "ABS", "ASA", "PLA", "PC", "PA"):
        if key in t:
            return key
    return "PLA"


def strain_rotation(theta: float) -> np.ndarray:
    """T such that strain_strand = T @ strain_global for a strand at angle theta."""
    c, s = np.cos(theta), np.sin(theta)
    return np.array([
        [c * c, s * s, 0, 0, 0, c * s],
        [s * s, c * c, 0, 0, 0, -c * s],
        [0, 0, 1, 0, 0, 0],
        [0, 0, 0, c, -s, 0],
        [0, 0, 0, s, c, 0],
        [-2 * c * s, 2 * c * s, 0, 0, 0, c * c - s * s],
    ])


def angular_basis(c: np.ndarray) -> np.ndarray:
    """(5,36) coefficients so that the stiffness of a strand at angle t is
    [1, cos2t, sin2t, cos4t, sin4t] @ basis. This makes orientation averaging a
    matter of summing five numbers per strand.
    """
    t = np.linspace(0, np.pi, 9)[:-1]
    rotated = np.array([(strain_rotation(a).T @ c @ strain_rotation(a)).ravel() for a in t])
    trig = np.stack([np.ones_like(t), np.cos(2 * t), np.sin(2 * t), np.cos(4 * t), np.sin(4 * t)], 1)
    return np.linalg.lstsq(trig, rotated, rcond=None)[0]
