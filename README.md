# LayerFEM

> **Experimental.** The results have not been checked against real broken prints.
> Do not rely on them for anything where a failure could hurt someone or cause damage.

Finds out where a 3D print will break, from its G-code. You mark where the part
is held and where it is loaded; LayerFEM computes the stress in every printed
strand and shows how close each one is to failing.

![A PETG hammer latch, held at the top and pushed down on its arm. The strands where the arm meets the neck are brightest, and a ring marks the spot where layers would separate first.](docs/screenshot.png)

## Run

    uv sync
    uv run layerfem

It opens http://127.0.0.1:8317. Everything runs on this computer.

1. Drop in a sliced `.gcode` or `.gcode.3mf`. An `.stl` is sliced first with the
   installed AnycubicSlicerNext or OrcaSlicer, using the printer selected there.
2. **Add support**, then click the surfaces that are held.
3. **Add force**, click where it acts, and set newtons and direction.
4. Check the material and press **Analyze**.

## How it works

| Step | File |
|---|---|
| G-code to strands (position, width, height, volume, feature type) | `layerfem/gcode.py` |
| Strands to voxels: fill fraction and strand directions per voxel | `layerfem/voxel.py` |
| Direction-dependent stiffness and strengths | `layerfem/material.py` |
| 3D FEM solve, then stress and failure per strand | `layerfem/solver.py` |
| Slicing STLs through the installed slicer | `layerfem/slicer.py` |
| Local server and browser UI | `layerfem/server.py`, `layerfem/static/` |

A dense voxel behaves like solid plastic that is stiffest along its strands.
A sparsely filled one behaves like thin upright walls: stiff in the plane of
each wall, soft across it. Each strand is then checked for four kinds of failure:
the strand breaks, neighbouring strands separate, layers separate, or it is crushed.

The reported peak is the level that 99.9 % of the plastic stays below, because
the very highest value at a sharp corner or support edge depends on the mesh.

## How far to trust it

- Material presets are typical values, not measurements. Print and break a
  coupon, then edit the values, if you need real numbers.
- Comparisons (this infill or that one, flat or upright) are more reliable than
  absolute breaking forces.
- Deflection of solid test beams matched beam theory mostly within 10 % (worst
  case about 20 %) with 4 or more elements across the thickness. With 2 or fewer
  it can be off by half or more. Reduce the element size and see whether the
  answer changes.
- Not modelled: buckling, impact, fatigue, creep, heat, warping stress, contact,
  the part's own weight, and gaps from poor printing. The result is linear, so
  large bending and TPU are rough guesses.
- Infill whose lines cross only every other layer (rectilinear) is weaker in
  reality than computed here, because it is treated as continuous walls.

## Tests

    uv run pytest

## License

MIT, see [LICENSE](LICENSE). The bundled [three.js](https://threejs.org) is also MIT licensed.
