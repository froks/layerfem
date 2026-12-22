"""Tiny slicer producing solid, axis-aligned bars for the tests."""


def solid_box(lx, ly, lz, along="x", width=0.4, layer=0.2, alternate=False):
    """Relative-E G-code of a fully dense box with strands along x or y."""
    area = 3.141592653589793 / 4 * 1.75 ** 2
    out = ["M83", "G90", ";TYPE:Internal solid infill", f";WIDTH:{width}", f";HEIGHT:{layer}"]
    for k in range(round(lz / layer)):
        out.append(f"G1 Z{(k + 1) * layer:.3f}")
        d = along if not alternate or k % 2 == 0 else ("y" if along == "x" else "x")
        run, span = (lx, ly) if d == "x" else (ly, lx)
        e = run * width * layer / area
        for i in range(round(span / width)):
            c = (i + 0.5) * width
            a, b = ((0, c), (run, c)) if d == "x" else ((c, 0), (c, run))
            out.append(f"G0 X{a[0]:.3f} Y{a[1]:.3f}")
            out.append(f"G1 X{b[0]:.3f} Y{b[1]:.3f} E{e:.6f}")
    return "\n".join(out)
