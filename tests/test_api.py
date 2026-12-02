"""API tests with FastAPI's TestClient. No webcam, no serial port, no real Arduino."""

from __future__ import annotations

import json

import numpy as np
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from gesturelink import cli
from gesturelink.api import create_app
from gesturelink.api.board import BoardManager, MockBoard
from gesturelink.data.io import read_samples
from gesturelink.data.prepare import prepare_dataset
from gesturelink.model.predict import GesturePredictor, Prediction
from gesturelink.model.train import TrainConfig, train

# ----------------------------------------------------------------- fixtures


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory, fixture_csv, labels):
    """Train a tiny model once on the fixture CSV (about a second on CPU)."""
    root = tmp_path_factory.mktemp("api_model")
    prepare_dataset(fixture_csv, root / "processed", labels)
    cfg = TrainConfig(
        data=str(root / "processed" / "dataset.npz"), out_dir=str(root / "out"), epochs=60
    )
    train(cfg, labels, verbose=False)
    return root / "out" / "gesturelink.pt"


@pytest.fixture(scope="module")
def hands(fixture_csv):
    """One raw sample per gesture, as plain nested lists (what a client would send)."""
    first = {}
    for s in read_samples(fixture_csv):
        first.setdefault(s.label, s)
    return {k: v.landmarks.tolist() for k, v in first.items()}


class StubPredictor:
    """Returns scripted predictions so tests control confidence and sequence exactly."""

    def __init__(self, labels, script=None):
        self.labels = list(labels.names)
        self.val_accuracy = 0.9
        self.script = list(script or [])
        self.calls = 0

    def predict(self, landmarks, handedness=None):
        self.calls += 1
        item = self.script.pop(0) if self.script else ("fist", 0.99)
        if item is None:
            return None
        label, conf = item
        rest = (1 - conf) / (len(self.labels) - 1)
        probs = {n: (conf if n == label else rest) for n in self.labels}
        return Prediction(label, self.labels.index(label), conf, probs)


@pytest.fixture
def client(checkpoint):
    app = create_app(checkpoint)
    with TestClient(app) as c:
        yield c


def stub_client(labels, script=None, **kw):
    stub = StubPredictor(labels, script)
    app = create_app(None, predictor=stub, **kw)
    return TestClient(app), stub


@pytest.fixture
def flat_hand(hands):
    return np.asarray(hands["fist"]).reshape(-1).tolist()


# ------------------------------------------------------------ health / lists


def test_health_with_model(client, labels):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["model_loaded"] is True
    assert body["num_labels"] == len(labels) and body["val_accuracy"] is not None
    assert body["board"] == {"connected": False, "mock": False, "port": None}


def test_health_and_predict_without_model(tmp_path, hands):
    with TestClient(create_app(tmp_path / "missing.pt")) as c:
        assert c.get("/health").json()["model_loaded"] is False
        r = c.post("/predict", json={"landmarks": hands["fist"]})
        assert r.status_code == 503
        # lists still work, the dashboard can show gestures before a model exists
        assert len(c.get("/labels").json()) == 7


def test_labels_and_gestures(client, labels):
    assert client.get("/labels").json() == list(labels.names)
    gestures = client.get("/gestures").json()
    assert [g["name"] for g in gestures] == list(labels.names)
    assert [g["id"] for g in gestures] == list(range(len(labels)))
    fist = gestures[1]
    assert fist["description"] and {"type": "servo", "degrees": 0} in fist["actions"]


def test_cors_allows_the_dev_frontend(client):
    r = client.get("/health", headers={"Origin": "http://localhost:5173"})
    assert r.headers["access-control-allow-origin"] == "http://localhost:5173"
    r = client.get("/health", headers={"Origin": "http://evil.example"})
    assert "access-control-allow-origin" not in r.headers


# ------------------------------------------------------------------ predict


def test_predict_each_gesture(client, hands):
    hits = 0
    for name, lm in hands.items():
        body = client.post("/predict", json={"landmarks": lm}).json()
        hits += body["label"] == name
        assert 0 <= body["confidence"] <= 1
        assert sum(body["probabilities"].values()) == pytest.approx(1.0, abs=0.01)
        assert body["executed"] == [] and body["latency_ms"] >= 0
    assert hits >= 6  # 7 gestures, clean synthetic data (and training rows)


def test_predict_flat_and_nested_agree(client, hands, flat_hand):
    a = client.post("/predict", json={"landmarks": hands["fist"]}).json()
    b = client.post("/predict", json={"landmarks": flat_hand, "handedness": "Right"}).json()
    assert a["label"] == b["label"] and a["confidence"] == pytest.approx(b["confidence"])


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"landmarks": [[0.1, 0.2, 0.3]] * 20},  # one landmark short
        {"landmarks": [0.1] * 62},
        {"landmarks": [[0.1, 0.2]] * 21 + [[0.1]] * 0},  # 42 values
        {"landmarks": "nope"},
        {"landmarks": [[0.1] * 3] * 21, "handedness": "Middle"},
        {"landmarks": [[0.1] * 3] * 21, "bogus": 1},
        {"landmarks": [[0.1] * 3] * 21, "execute": "maybe"},
    ],
)
def test_predict_rejects_bad_payloads(client, payload):
    assert client.post("/predict", json=payload).status_code == 422


def test_predict_rejects_nan(client):
    # python's json module accepts NaN, so the model has to catch it itself
    raw = '{"landmarks": [' + ",".join(["NaN"] + ["0.1"] * 62) + "]}"
    r = client.post("/predict", content=raw, headers={"content-type": "application/json"})
    assert r.status_code == 422


def test_predict_degenerate_hand_is_422(client, hands):
    lm = np.asarray(hands["fist"])
    lm[9] = lm[0]  # middle knuckle on the wrist -> no palm size to normalize by
    r = client.post("/predict", json={"landmarks": lm.tolist()})
    assert r.status_code == 422 and "degenerate" in r.json()["detail"]


def test_predict_matches_the_predictor_directly(checkpoint, hands):
    direct = GesturePredictor(checkpoint).predict(np.asarray(hands["peace"]))
    with TestClient(create_app(checkpoint)) as c:
        body = c.post("/predict", json={"landmarks": hands["peace"]}).json()
    assert body["label"] == direct.label
    assert body["confidence"] == pytest.approx(direct.confidence, abs=1e-3)


# ------------------------------------------------------------------ execute


def test_execute_without_board_is_409(labels, hands):
    c, stub = stub_client(labels)
    r = c.post("/predict", json={"landmarks": hands["fist"], "execute": True})
    assert r.status_code == 409 and "not connected" in r.json()["detail"]
    assert stub.calls == 0  # refused before the model ran


def test_execute_sends_mapped_actions_to_the_board(labels, hands):
    boards = []

    def factory(port):
        boards.append(MockBoard())
        return boards[-1]

    c, _ = stub_client(labels, [("thumbs_up", 0.95)], board_factory=factory)
    assert c.post("/board/connect", json={"port": "COM_X"}).json()["connected"] is True
    body = c.post("/predict", json={"landmarks": hands["fist"], "execute": True}).json()
    assert body["label"] == "thumbs_up" and body["accepted"] is True
    assert [e["reply"] for e in body["executed"]] == ["OK SERVO 90", "OK LED 3", "OK LCD 0"]
    assert boards[0].sent == ["SERVO 90", "LED 3", "LCD 0 thumbs_up"]


def test_low_confidence_prediction_does_not_move_the_board(labels, hands):
    c, _ = stub_client(labels, [("fist", 0.4)], min_confidence=0.6)
    c.post("/board/connect", json={"mock": True})
    body = c.post("/predict", json={"landmarks": hands["fist"], "execute": True}).json()
    assert body["accepted"] is False and body["executed"] == []
    assert c.get("/board/status").json()["servo"] == 0  # untouched


def test_none_gesture_has_no_actions(labels, hands):
    c, _ = stub_client(labels, [("none", 0.99)])
    c.post("/board/connect", json={"mock": True})
    body = c.post("/predict", json={"landmarks": hands["fist"], "execute": True}).json()
    assert body["label"] == "none" and body["executed"] == []


def test_firmware_error_maps_to_502(labels, hands):
    class Port:
        written = False

        def write(self, d):
            self.written = True

        def flush(self):
            pass

        def readline(self):
            return b"ERR busy\r\n" if self.written else b""

        def close(self):
            pass

    from gesturelink.serial_client import BoardClient

    def factory(port):
        return BoardClient(port, timeout=0.05, boot_timeout=0.01,
                           serial_factory=lambda *a: Port()).open()

    c, _ = stub_client(labels, [("fist", 0.99)], board_factory=factory)
    c.post("/board/connect", json={"port": "COM_FAKE"})
    r = c.post("/predict", json={"landmarks": [[0.1] * 3] * 21, "execute": True})
    assert r.status_code == 502 and "busy" in r.json()["detail"]


def test_board_timeout_maps_to_504(labels):
    class Silent:
        def write(self, d):
            pass

        def flush(self):
            pass

        def readline(self):
            return b""

        def close(self):
            pass

    from gesturelink.serial_client import BoardClient

    def factory(port):
        return BoardClient(port, timeout=0.05, boot_timeout=0.01,
                           serial_factory=lambda *a: Silent()).open()

    c, _ = stub_client(labels, board_factory=factory)
    c.post("/board/connect", json={"port": "COM_FAKE"})
    r = c.post("/board/command", json={"type": "servo", "degrees": 10})
    assert r.status_code == 504


# ------------------------------------------------------------------ mapping


def test_mapping_roundtrip(client, hands):
    assert "ok" in client.get("/mapping").json()
    new = [{"type": "servo", "degrees": 10}, {"type": "led", "value": "0x5"}]
    r = client.put("/mapping/peace", json={"actions": new})
    assert r.status_code == 200
    # the led value is normalized to a plain mask
    assert r.json() == [{"type": "servo", "degrees": 10}, {"type": "led", "value": 5}]
    gestures = {g["name"]: g for g in client.get("/gestures").json()}
    assert gestures["peace"]["actions"] == r.json()


def test_mapping_errors(client):
    assert client.put("/mapping/wave", json={"actions": []}).status_code == 404
    bad = {"actions": [{"type": "servo", "degrees": 500}]}
    assert client.put("/mapping/fist", json=bad).status_code == 422
    assert client.put("/mapping/fist", json={"actions": [{"type": "x"}]}).status_code == 422


def test_custom_mapping_is_used_by_predict(labels, hands, tmp_path):
    f = tmp_path / "actions.json"
    f.write_text(json.dumps({"gestures": {"fist": [{"type": "servo", "degrees": 7}]}}))
    c, _ = stub_client(labels, [("fist", 0.9)], actions_path=f)
    c.post("/board/connect", json={"mock": True})
    body = c.post("/predict", json={"landmarks": hands["fist"], "execute": True}).json()
    assert [e["reply"] for e in body["executed"]] == ["OK SERVO 7"]


# -------------------------------------------------------------------- board


def test_board_lifecycle(labels):
    c, _ = stub_client(labels)
    assert c.get("/board").json() == {"connected": False, "mock": False, "port": None}
    assert c.get("/board/status").status_code == 409
    assert c.post("/board/command", json={"type": "servo", "degrees": 5}).status_code == 409

    assert c.post("/board/connect", json={"mock": True}).json() == {
        "connected": True, "mock": True, "port": "mock"
    }
    r = c.post("/board/command", json={"type": "servo", "degrees": 120})
    assert r.json()["reply"] == "OK SERVO 120"
    c.post("/board/command", json={"type": "led", "value": "on"})
    c.post("/board/command", json={"type": "lcd", "row": 1, "text": "hello"})
    status = c.get("/board/status").json()
    assert (status["servo"], status["led"]) == (120, 15)

    assert c.post("/board/disconnect").json()["connected"] is False
    assert c.get("/board/status").status_code == 409


@pytest.mark.parametrize(
    "cmd",
    [
        {"type": "servo", "degrees": 181},
        {"type": "servo"},
        {"type": "led", "value": 16},
        {"type": "lcd", "row": 5, "text": "x"},
        {"type": "reboot"},
        {},
    ],
)
def test_board_command_validation(labels, cmd):
    c, _ = stub_client(labels)
    c.post("/board/connect", json={"mock": True})
    assert c.post("/board/command", json=cmd).status_code == 422


def test_board_connect_failure_is_409(labels):
    def boom(port):
        raise OSError("could not open port")

    c, _ = stub_client(labels, board_factory=boom)
    r = c.post("/board/connect", json={"port": "COM99"})
    assert r.status_code == 409 and "could not open" in r.json()["detail"]
    assert c.get("/board").json()["connected"] is False


def test_startup_board_options(labels):
    app = create_app(None, predictor=StubPredictor(labels), board_port="mock")
    with TestClient(app) as c:
        assert c.get("/board").json()["mock"] is True
    assert not app.state.board.connected  # closed on shutdown

    def boom(port):
        raise OSError("nope")

    app = create_app(None, predictor=StubPredictor(labels), board_port="COM77", board_factory=boom)
    with TestClient(app) as c:  # a missing board must not stop the server from starting
        assert c.get("/health").json()["board"]["connected"] is False


# ---------------------------------------------------------------- websocket


def test_ws_streams_predictions_and_fires_once(labels, hands):
    script = [("fist", 0.9)] * 4 + [("ok", 0.9)] * 3
    c, _ = stub_client(labels, script)
    c.post("/board/connect", json={"mock": True})
    frame = {"landmarks": hands["fist"]}
    with c.websocket_connect("/ws/predict?window=3&execute=true") as ws:
        msgs = []
        for _ in script:
            ws.send_json(frame)
            msgs.append(ws.receive_json())
    assert all(m["type"] == "prediction" for m in msgs)
    stable = [m["stable"] for m in msgs]
    assert stable == [False, False, True, False, False, False, True]
    fired = [m["executed"] for m in msgs if m["stable"]]
    assert fired[0][0]["reply"] == "OK SERVO 0"  # fist
    assert fired[1][0]["reply"] == "OK SERVO 135"  # ok
    assert msgs[0]["latency_ms"] >= 0 and msgs[0]["board_error"] is None


def test_ws_without_execute_never_touches_the_board(labels, hands):
    c, _ = stub_client(labels, [("fist", 0.9)] * 3)
    c.post("/board/connect", json={"mock": True})
    with c.websocket_connect("/ws/predict?window=1") as ws:
        ws.send_json({"landmarks": hands["fist"]})
        msg = ws.receive_json()
    assert msg["stable"] is True and msg["executed"] == []
    assert c.get("/board/status").json()["servo"] == 0


def test_ws_low_confidence_never_stabilizes(labels, hands):
    c, _ = stub_client(labels, [("fist", 0.3)] * 5, min_confidence=0.6)
    with c.websocket_connect("/ws/predict?window=2") as ws:
        for _ in range(5):
            ws.send_json({"landmarks": hands["fist"]})
            msg = ws.receive_json()
            assert msg["accepted"] is False and msg["stable"] is False


def test_ws_handles_bad_messages_and_no_hand(labels, hands):
    c, _ = stub_client(labels, [None, ("fist", 0.9)])
    with c.websocket_connect("/ws/predict") as ws:
        ws.send_text("this is not json")
        assert ws.receive_json()["type"] == "error"
        ws.send_json({"landmarks": [1, 2, 3]})
        err = ws.receive_json()
        assert err["type"] == "error" and err["detail"]
        ws.send_json([1, 2])
        assert ws.receive_json()["type"] == "error"
        ws.send_json({"landmarks": hands["fist"]})
        assert ws.receive_json() == {"type": "no_hand"}
        # the connection survived all of that
        ws.send_json({"landmarks": hands["fist"]})
        assert ws.receive_json()["label"] == "fist"


def test_ws_reports_board_errors_but_keeps_streaming(labels, hands):
    c, _ = stub_client(labels, [("fist", 0.9)] * 2)  # execute requested, board never connected
    with c.websocket_connect("/ws/predict?window=1&execute=true") as ws:
        ws.send_json({"landmarks": hands["fist"]})
        msg = ws.receive_json()
        assert msg["stable"] is True and "not connected" in msg["board_error"]
        ws.send_json({"landmarks": hands["fist"]})
        assert ws.receive_json()["type"] == "prediction"


def test_ws_without_model_closes(tmp_path):
    with TestClient(create_app(tmp_path / "missing.pt")) as c:
        with pytest.raises(WebSocketDisconnect) as info:
            with c.websocket_connect("/ws/predict") as ws:
                ws.receive_json()
        assert info.value.code == 1013


def test_ws_rejects_bad_window(labels):
    c, _ = stub_client(labels)
    with pytest.raises(WebSocketDisconnect), c.websocket_connect("/ws/predict?window=0") as ws:
        ws.receive_json()


def test_ws_real_model(client, hands):
    with client.websocket_connect("/ws/predict?window=2") as ws:
        for _ in range(2):
            ws.send_json({"landmarks": hands["open_palm"]})
            msg = ws.receive_json()
    assert msg["label"] == "open_palm" and msg["stable"] is True


# ----------------------------------------------------------------- app setup


def test_label_mismatch_is_refused(labels):
    stub = StubPredictor(labels)
    stub.labels = stub.labels[:-1] + ["wave"]
    with pytest.raises(ValueError, match="do not match"):
        create_app(None, predictor=stub)


def test_bad_min_confidence_is_refused(labels):
    with pytest.raises(ValueError):
        create_app(None, predictor=StubPredictor(labels), min_confidence=1.5)


def test_app_from_env(monkeypatch, checkpoint):
    from gesturelink.api import app_from_env

    monkeypatch.setenv("GESTURELINK_CHECKPOINT", str(checkpoint))
    monkeypatch.setenv("GESTURELINK_MIN_CONF", "0.8")
    with TestClient(app_from_env()) as c:
        body = c.get("/health").json()
    assert body["model_loaded"] is True and body["min_confidence"] == 0.8


def test_openapi_lists_the_endpoints(client):
    paths = set(client.get("/openapi.json").json()["paths"])
    assert {"/health", "/labels", "/gestures", "/predict", "/mapping/{gesture}",
            "/board/connect", "/board/command"} <= paths


def test_manager_is_shared_by_the_app(labels):
    app = create_app(None, predictor=StubPredictor(labels))
    assert isinstance(app.state.board, BoardManager)


# ---------------------------------------------------------------------- cli


def test_cli_serve_starts_uvicorn(monkeypatch, checkpoint, capsys):
    calls = {}
    monkeypatch.setattr("uvicorn.run", lambda app, **kw: calls.update(app=app, **kw))
    code = cli.main(["serve", "--checkpoint", str(checkpoint), "--port", "8123", "--board", "mock"])
    assert code == 0
    assert calls["port"] == 8123 and calls["host"] == "127.0.0.1"
    assert "/docs" in capsys.readouterr().out


def test_cli_serve_reports_bad_config(tmp_path, capsys):
    code = cli.main(["serve", "--actions", str(tmp_path / "nope.json")])
    assert code == 1 and "cannot start" in capsys.readouterr().out
