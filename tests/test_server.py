import json

import numpy as np
from fastapi.testclient import TestClient

from layerfem.server import app
from helpers import solid_box

client = TestClient(app)


def unpack(raw):
    n = int(np.frombuffer(raw, np.uint32, 1)[0])
    head = json.loads(raw[4:4 + n])
    return head, {k: np.frombuffer(raw, v["type"], v["length"], 4 + n + v["offset"]) for k, v in head["arrays"].items()}


def test_upload_pick_solve():
    r = client.post("/api/model", files={"file": ("bar.gcode", solid_box(20, 4, 4))})
    assert r.status_code == 200, r.text
    part = r.json()
    url = f"/api/model/{part['id']}"
    assert client.post(url + "/mesh", json={"element_size": 1.0}).json()["elements"] == 320
    _, geo = unpack(client.get(url + "/geometry").content)
    x = geo["corners"].reshape(-1, 4, 3)[:, :, 0]
    left, right = np.flatnonzero((x < 0.01).all(1)).tolist(), np.flatnonzero((x > 19.99).all(1)).tolist()
    material = client.get("/api/setup").json()["materials"]["PLA"]
    body = {"material": material, "fixed": left, "loads": [{"faces": right, "force": [0, 0, -20]}]}
    r = client.post(url + "/solve", json=body)
    assert r.status_code == 200, r.text
    info, res = unpack(r.content)
    assert info["safety"] > 0 and info["mode"] == "strand breaks"
    assert len(res["utilisation"]) == len(geo["feature"])
    d1 = res["d1"].reshape(-1, 3)
    assert d1[:, 2].min() < -0.05

    r = client.post(url + "/solve", json={**body, "fixed": []})
    assert r.status_code == 422 and "fixed" in r.json()["detail"]


def test_bad_file_gives_a_readable_error():
    r = client.post("/api/model", files={"file": ("x.gcode", b"hello")})
    assert r.status_code == 422 and "No extrusion" in r.json()["detail"]
