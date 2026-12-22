"""Local web server: JSON for control, packed binary arrays for geometry."""
from __future__ import annotations

import json
import threading
import uuid
from collections import OrderedDict
from dataclasses import asdict
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import slicer
from .material import PRESETS, Material, match_preset
from .model import Model
from .solver import MODES, sample_displacement, solve

KEEP_MODELS = 3
app = FastAPI(title="LayerFEM")
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"])
_models: OrderedDict[str, Model] = OrderedDict()
_busy = threading.Lock()  # meshing and solving use all cores; one at a time


@app.exception_handler(ValueError)
def _value_error(_: Request, exc: ValueError):
    return JSONResponse({"detail": str(exc)}, status_code=422)


def pack(header: dict, **arrays) -> Response:
    """[uint32 header length][JSON header padded to 4 bytes][arrays, each 4-byte aligned]."""
    index, blobs, offset = {}, [], 0
    for name, a in arrays.items():
        a = np.ascontiguousarray(a)
        a = a.astype({"f": np.float32, "u": np.uint8, "i": np.int32}[a.dtype.kind])
        raw = a.tobytes()
        raw += b"\0" * (-len(raw) % 4)
        index[name] = {"type": a.dtype.name, "length": a.size, "offset": offset}
        blobs.append(raw)
        offset += len(raw)
    head = json.dumps({**header, "arrays": index}).encode()
    head += b" " * (-len(head) % 4)
    return Response(b"".join([np.uint32(len(head)).tobytes(), head, *blobs]), media_type="application/octet-stream")


def _get(model_id: str) -> Model:
    if model_id not in _models:
        raise HTTPException(404, "This part is no longer loaded. Open the file again.")
    _models.move_to_end(model_id)
    return _models[model_id]


def _add(name: str, data: bytes) -> dict:
    with _busy:
        model = Model(name, data)
    model_id = uuid.uuid4().hex
    _models[model_id] = model
    while len(_models) > KEEP_MODELS:
        _models.popitem(last=False)
    summary = model.summary()
    return {"id": model_id, "preset": match_preset(summary["filament"]), **summary}


@app.get("/api/setup")
def setup():
    return {"materials": {k: asdict(v) for k, v in PRESETS.items()}, "modes": MODES, "slicer": slicer.available()}


@app.post("/api/model")
def upload(file: UploadFile = File()):
    return _add(file.filename or "part.gcode", file.file.read())


@app.post("/api/slice")
def slice_upload(file: UploadFile = File(), process: str = Form(), filament: str = Form(),
                 infill: int = Form(), pattern: str = Form(), walls: int = Form()):
    return _add(file.filename or "part.stl",
                slicer.slice_stl(file.file.read(), process, filament, infill, pattern, walls))


class MeshRequest(BaseModel):
    element_size: float | None = None


@app.post("/api/model/{model_id}/mesh")
def remesh(model_id: str, req: MeshRequest):
    model = _get(model_id)
    with _busy:
        model.mesh(req.element_size)
    return model.summary()


@app.get("/api/model/{model_id}/geometry")
def geometry(model_id: str):
    m = _get(model_id)
    with _busy:
        p = m.pieces
        return pack({}, p0=p.p0, p1=p.p1, size=np.stack([p.width, p.height], 1), feature=p.feature,
                    corners=m.corners, normals=m.normals)


class Load(BaseModel):
    faces: list[int]
    force: tuple[float, float, float]


class SolveRequest(BaseModel):
    material: dict[str, float]
    fixed: list[int]
    loads: list[Load]


@app.post("/api/model/{model_id}/solve")
def run(model_id: str, req: SolveRequest):
    m = _get(model_id)
    try:
        material = Material(**req.material)
    except TypeError:
        raise HTTPException(422, "Incomplete material data.") from None
    with _busy:
        sol = solve(m.grid, m.pieces, material, m.face_nodes(req.fixed),
                    [(m.face_nodes(l.faces), l.force) for l in req.loads])
        half = np.zeros(len(m.pieces.p0)), np.zeros(len(m.pieces.p0)), m.pieces.height / 2
        down = np.stack(half, 1)
        return pack({**sol.info, "failure": sol.info["mode"]}, utilisation=sol.utilisation, mode=sol.mode,
                    strand=sol.stress[:, 0], bond=sol.stress[:, 1], layer=sol.stress[:, 2],
                    d0=sample_displacement(m.grid, sol.displacement, m.pieces.p0 - down),
                    d1=sample_displacement(m.grid, sol.displacement, m.pieces.p1 - down))


app.mount("/", StaticFiles(directory=Path(__file__).parent / "static", html=True))
