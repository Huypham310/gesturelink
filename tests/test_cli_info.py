"""`gesturelink info` and its probes, with cv2 / pyserial mocked so no hardware is needed."""

import types

import numpy as np
import pytest

from gesturelink import cli


class FakeCapture:
    """Stands in for cv2.VideoCapture: only some camera indexes 'exist'."""

    working = {0: (640, 480), 2: (1280, 720)}
    opened: list[int] = []
    released: list[int] = []

    def __init__(self, index, backend=None):
        self.index = index
        FakeCapture.opened.append(index)

    def isOpened(self):
        return self.index in self.working

    def read(self):
        w, h = self.working[self.index]
        # numpy frames are (height, width, channels)
        return True, np.zeros((h, w, 3), dtype=np.uint8)

    def release(self):
        FakeCapture.released.append(self.index)


@pytest.fixture
def fake_cv2(monkeypatch):
    import cv2

    FakeCapture.opened, FakeCapture.released = [], []
    FakeCapture.working = {0: (640, 480), 2: (1280, 720)}
    monkeypatch.setattr(cv2, "VideoCapture", FakeCapture)
    return FakeCapture


def test_probe_cameras_lists_only_working_indexes(fake_cv2):
    assert cli.probe_cameras(max_index=4) == [(0, 640, 480), (2, 1280, 720)]
    # every capture must be released, even the ones that never opened
    assert sorted(fake_cv2.released) == [0, 1, 2, 3]


def test_probe_cameras_skips_camera_that_opens_but_gives_no_frame(fake_cv2, monkeypatch):
    class NoFrame(FakeCapture):
        def read(self):
            # driver opens but gives no frame (mở được nhưng không đọc được frame)
            return False, None

    import cv2

    monkeypatch.setattr(cv2, "VideoCapture", NoFrame)
    assert cli.probe_cameras(max_index=2) == []


def test_probe_cameras_releases_on_read_error(monkeypatch):
    import cv2

    released = []

    class Boom(FakeCapture):
        working = {0: (2, 2)}

        def read(self):
            raise RuntimeError("driver crashed")

        def release(self):
            released.append(self.index)

    monkeypatch.setattr(cv2, "VideoCapture", Boom)
    with pytest.raises(RuntimeError):
        cli.probe_cameras(max_index=1)
    assert released == [0]  # the finally block still ran


def test_probe_serial_ports_formats_device_and_description(monkeypatch):
    from serial.tools import list_ports

    ports = [
        types.SimpleNamespace(device="COM3", description="Arduino Uno"),
        types.SimpleNamespace(device="COM7", description="USB Serial"),
    ]
    monkeypatch.setattr(list_ports, "comports", lambda: ports)
    assert cli.probe_serial_ports() == ["COM3 (Arduino Uno)", "COM7 (USB Serial)"]


def test_info_prints_versions_and_devices(monkeypatch, capsys):
    monkeypatch.setattr(cli, "probe_cameras", lambda: [(0, 640, 480), (1, 320, 240)])
    monkeypatch.setattr(cli, "probe_serial_ports", lambda: ["COM3 (Arduino Uno)"])
    assert cli.main(["info"]) == 0
    out = capsys.readouterr().out
    assert f"gesturelink {cli.__version__}" in out
    assert "opencv" in out and "mediapipe" in out
    assert "#0 640x480, #1 320x240" in out
    assert "COM3 (Arduino Uno)" in out


def test_info_with_nothing_plugged_in(monkeypatch, capsys):
    monkeypatch.setattr(cli, "probe_cameras", lambda: [])
    monkeypatch.setattr(cli, "probe_serial_ports", lambda: [])
    assert cli.main(["info"]) == 0
    out = capsys.readouterr().out
    assert "cameras     none" in out
    assert "none (plug in the Arduino)" in out


@pytest.mark.camera
def test_live_camera_probe():
    """Needs a real webcam: GESTURELINK_CAMERA=1 pytest -m camera."""
    found = cli.probe_cameras(max_index=2)
    assert found, "no camera opened"
    _, w, h = found[0]
    assert w > 0 and h > 0
