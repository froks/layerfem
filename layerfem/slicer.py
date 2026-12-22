"""Slice an STL with the locally installed Orca-family slicer.

An STL only describes the outer shape. Strength comes from walls, infill and
layer direction, so an STL has to be sliced before it can be analysed.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

# (binary, config directory)
SLICERS = [("AnycubicSlicerNext", "AnycubicSlicerNext"), ("orca-slicer", "OrcaSlicer")]
PATTERNS = ["grid", "gyroid", "cubic", "honeycomb", "triangles", "rectilinear"]
TIMEOUT = 300


class SlicerError(ValueError):
    pass


def _find():
    for binary, folder in SLICERS:
        exe, config = shutil.which(binary), Path.home() / ".config" / folder
        if exe and (config / "system").is_dir():
            return exe, binary, config
    return None


def _presets(config: Path, kind: str) -> dict[str, Path]:
    return {p.stem: p for p in (config / "system").glob(f"*/{kind}/**/*.json")}


def _active_machine(config: Path) -> str | None:
    for conf in config.glob("*.conf"):
        try:
            text = conf.read_text(errors="replace")
            data = json.loads(text[:text.rindex("}") + 1])  # a checksum line follows the JSON
            return data["presets"]["machine"]
        except (ValueError, KeyError, TypeError, OSError):
            continue
    return None


def _flatten(presets: dict[str, Path], name: str) -> dict:
    """Resolve preset inheritance; the slicer's command line does not."""
    data = json.loads(presets[name].read_text())
    base = _flatten(presets, data["inherits"]) if data.get("inherits") in presets else {}
    base.update(data)
    base.pop("inherits", None)
    base["from"] = "system"
    return base


def available() -> dict | None:
    found = _find()
    if not found:
        return None
    _, name, config = found
    machine = _active_machine(config)
    if machine not in _presets(config, "machine"):
        return None
    suffix = f"@{machine}"
    ours = lambda kind: sorted(p for p in _presets(config, kind) if p.endswith(suffix))
    if not ours("process") or not ours("filament"):
        return None
    return {"slicer": name, "machine": machine, "patterns": PATTERNS,
            "process": ours("process"), "filament": ours("filament")}


def slice_stl(data: bytes, process: str, filament: str, infill: int, pattern: str, walls: int) -> bytes:
    options = available()
    if not options:
        raise SlicerError("No supported slicer with a selected printer was found. Slice the STL yourself and open the G-code.")
    if process not in options["process"] or filament not in options["filament"] or pattern not in PATTERNS:
        raise SlicerError("Unknown slicing preset.")
    if not 0 <= infill <= 100 or not 1 <= walls <= 20:
        raise SlicerError("Infill must be 0-100 % and walls 1-20.")
    exe, _, config = _find()
    settings = {
        "machine": _flatten(_presets(config, "machine"), options["machine"]),
        "process": _flatten(_presets(config, "process"), process),
        "filament": _flatten(_presets(config, "filament"), filament),
    }
    settings["process"].update(sparse_infill_density=f"{infill}%", sparse_infill_pattern=pattern,
                               wall_loops=str(walls))
    with tempfile.TemporaryDirectory(prefix="layerfem-") as tmp:
        tmp = Path(tmp)
        for kind, values in settings.items():
            (tmp / f"{kind}.json").write_text(json.dumps(values))
        (tmp / "part.stl").write_bytes(data)
        (tmp / "out").mkdir()
        try:
            run = subprocess.run(
                [exe, "--datadir", str(tmp / "data"),
                 "--load-settings", f"{tmp}/machine.json;{tmp}/process.json",
                 "--load-filaments", f"{tmp}/filament.json",
                 "--arrange", "1", "--ensure-on-bed", "--slice", "0",
                 "--outputdir", str(tmp / "out"), str(tmp / "part.stl")],
                capture_output=True, text=True, errors="replace", timeout=TIMEOUT)
        except subprocess.TimeoutExpired:
            raise SlicerError("The slicer took too long. Slice the STL yourself and open the G-code.") from None
        plates = sorted((tmp / "out").glob("*.gcode"))
        if not plates:
            reason = ""
            try:
                reason = json.loads((tmp / "out" / "result.json").read_text()).get("error_string", "")
            except (OSError, ValueError):
                errors = re.findall(r"\[error\]\s*(.+)", run.stdout + run.stderr)
                reason = errors[-1] if errors else ""
            raise SlicerError(f"The slicer could not slice this STL. {reason}".strip())
        return plates[0].read_bytes()
