"""Unit tests for the pieces behind the API: actions, mapping, stabilizer, board manager."""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from gesturelink.api.actions import (
    ActionMap,
    LcdAction,
    LedAction,
    ServoAction,
    UnknownGesture,
    load_action_map,
    parse_actions,
)
from gesturelink.api.board import BoardManager, BoardUnavailable, MockBoard, run_action
from gesturelink.api.stabilizer import Stabilizer
from gesturelink.serial_client import BoardClient, BoardError

# ------------------------------------------------------------------ actions


@pytest.mark.parametrize("deg", [0, 90, 180])
def test_servo_action_ok(deg):
    assert ServoAction(degrees=deg).degrees == deg


@pytest.mark.parametrize("bad", [-1, 181, "90", 90.5, True, None])
def test_servo_action_rejects_bad_angles(bad):
    with pytest.raises(ValidationError):
        ServoAction(degrees=bad)


@pytest.mark.parametrize(
    ("value", "mask"), [("on", 15), ("off", 0), ("0x5", 5), (3, 3), (True, 15), (False, 0)]
)
def test_led_action_normalizes_to_mask(value, mask):
    assert LedAction(value=value).value == mask


@pytest.mark.parametrize("bad", [16, -1, "blue", "0x10"])
def test_led_action_rejects_bad_values(bad):
    with pytest.raises(ValidationError):
        LedAction(value=bad)


def test_lcd_action_validation():
    assert LcdAction(row=1, text="{label}").text == "{label}"
    with pytest.raises(ValidationError):
        LcdAction(row=2, text="x")
    with pytest.raises(ValidationError):
        LcdAction(row=0, text="caf\u00e9")  # not printable ASCII
    with pytest.raises(ValidationError):
        LcdAction(row=0, text="x" * 65)


def test_unknown_keys_are_rejected():
    # "degree" instead of "degrees" must not be silently ignored
    with pytest.raises(ValidationError):
        parse_actions([{"type": "servo", "degree": 90}])
    with pytest.raises(ValidationError):
        parse_actions([{"type": "buzzer"}])


# ------------------------------------------------------------------ mapping


def test_default_mapping_covers_every_label(labels):
    table = load_action_map(labels).to_dict()
    assert set(table) == set(labels.names)
    assert table["none"] == []  # "none" must never move anything
    assert {"type": "servo", "degrees": 0} in table["fist"]
    assert all(len(table[n]) > 0 for n in labels.names if n != "none")


def test_action_map_set_and_unknown(labels):
    amap = ActionMap(labels)
    assert amap.get("fist") == []
    amap.set("fist", parse_actions([{"type": "servo", "degrees": 10}]))
    assert amap.get("fist")[0].degrees == 10
    with pytest.raises(UnknownGesture):
        amap.set("wave", [])
    with pytest.raises(UnknownGesture):
        amap.get("wave")


def test_action_map_get_returns_a_copy(labels):
    amap = load_action_map(labels)
    amap.get("fist").clear()  # mutating the returned list must not touch the table
    assert amap.get("fist")


def test_load_action_map_errors(tmp_path, labels):
    with pytest.raises(FileNotFoundError):
        load_action_map(labels, tmp_path / "nope.json")
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"gestures": {"fist": [{"type": "servo", "degrees": 999}]}}))
    with pytest.raises(ValueError, match="fist"):
        load_action_map(labels, bad)
    unknown = tmp_path / "unknown.json"
    unknown.write_text(json.dumps({"gestures": {"wave": []}}))
    with pytest.raises(ValueError, match="wave"):
        load_action_map(labels, unknown)


# --------------------------------------------------------------- stabilizer


def test_stabilizer_fires_once_per_gesture():
    s = Stabilizer(window=3)
    out = [s.update(x) for x in ["fist", "fist", "fist", "fist", "fist"]]
    assert out == [None, None, "fist", None, None]


def test_stabilizer_needs_an_unbroken_streak():
    s = Stabilizer(window=3)
    out = [s.update(x) for x in ["fist", "fist", "ok", "fist", "fist", "fist"]]
    assert out == [None, None, None, None, None, "fist"]


def test_stabilizer_fires_on_change_and_again_after_hand_leaves():
    s = Stabilizer(window=2)
    assert [s.update(x) for x in ["fist", "fist", "ok", "ok"]] == [None, "fist", None, "ok"]
    # hand away for a full window -> the same gesture is allowed to fire again
    assert [s.update(x) for x in [None, None, "ok", "ok"]] == [None, None, None, "ok"]


def test_stabilizer_brief_dropout_does_not_refire():
    s = Stabilizer(window=2)
    assert [s.update(x) for x in ["ok", "ok", None, "ok", "ok"]] == [None, "ok", None, None, None]


def test_stabilizer_window_validation_and_reset():
    with pytest.raises(ValueError):
        Stabilizer(0)
    s = Stabilizer(1)
    assert s.update("ok") == "ok"
    s.reset()
    assert s.update("ok") == "ok"


# ------------------------------------------------------------- mock board


def test_mock_board_tracks_state_and_log():
    b = MockBoard()
    assert b.servo(45).raw == "OK SERVO 45"
    assert b.led("on").raw == "OK LED 15"
    b.lcd(0, "x" * 20)
    st = b.status()
    assert (st.servo, st.led) == (45, 15)
    assert b.lcd_rows[0] == "x" * 16
    assert b.sent[:2] == ["SERVO 45", "LED 15"]
    assert b.ping().tag == "PONG"


def test_mock_board_validates_like_the_real_client():
    b = MockBoard()
    with pytest.raises(ValueError):
        b.servo(181)
    with pytest.raises(ValueError):
        b.led(99)
    assert b.sent == []  # nothing "sent" for an invalid command


def test_run_action_substitutes_label():
    b = MockBoard()
    res = run_action(b, LcdAction(row=0, text="g: {label}"), "thumbs_up")
    assert b.sent == ["LCD 0 g: thumbs_up"]
    assert res.reply == "OK LCD 0" and res.action["type"] == "lcd"


# ----------------------------------------------------------- board manager


class _Port:
    """Tiny fake serial port: answers each write with the next scripted line."""

    def __init__(self, replies: list[str]):
        self.replies = [r.encode() + b"\r\n" for r in replies]
        self.written: list[bytes] = []
        self.closed = False

    def write(self, data):
        self.written.append(data)

    def flush(self):
        pass

    def readline(self):
        return self.replies.pop(0) if self.written and self.replies else b""

    def close(self):
        self.closed = True


def _client_factory(port_obj):
    def factory(port: str):
        return BoardClient(
            port, timeout=0.05, boot_timeout=0.01, serial_factory=lambda *a: port_obj
        ).open()

    return factory


def test_manager_requires_connection():
    m = BoardManager()
    assert not m.connected and m.info() == {"connected": False, "mock": False, "port": None}
    with pytest.raises(BoardUnavailable):
        m.execute([ServoAction(degrees=1)])
    with pytest.raises(BoardUnavailable):
        m.status()
    with pytest.raises(BoardUnavailable):
        m.ping()


def test_manager_mock_connect_execute_disconnect():
    m = BoardManager()
    assert m.connect("mock") == "mock"
    assert m.is_mock and m.connected
    out = m.execute([ServoAction(degrees=90), LedAction(value="on")])
    assert [r.reply for r in out] == ["OK SERVO 90", "OK LED 15"]
    assert m.status().servo == 90
    m.disconnect()
    assert not m.connected and m.port is None


def test_manager_with_real_client_on_fake_port():
    port = _Port(["OK SERVO 30", "ERR out_of_range"])
    m = BoardManager(_client_factory(port))
    m.connect("COM_FAKE")
    assert not m.is_mock and m.port == "COM_FAKE"
    assert m.execute([ServoAction(degrees=30)])[0].reply == "OK SERVO 30"
    with pytest.raises(BoardError) as info:
        m.execute([ServoAction(degrees=31)])
    assert info.value.code == "out_of_range"
    m.disconnect()
    assert port.closed


def test_manager_open_failure_becomes_unavailable():
    def boom(port):
        raise OSError("port busy")

    m = BoardManager(boom)
    with pytest.raises(BoardUnavailable, match="port busy"):
        m.connect("COM9")
    assert not m.connected


def test_manager_reconnect_closes_previous_board():
    port = _Port([])
    m = BoardManager(_client_factory(port))
    m.connect("COM_A")
    m.connect("mock")
    assert port.closed and m.is_mock
