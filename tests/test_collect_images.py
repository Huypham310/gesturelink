"""Edge cases of the offline image / camera frame sources in data/collect.py."""

import cv2
import numpy as np
import pytest

from gesturelink.data import collect
from gesturelink.data.collect import camera_frames, image_frames


def write_img(path, value=0):
    cv2.imwrite(str(path), np.full((4, 4, 3), value, dtype=np.uint8))


def test_image_frames_sorted_with_33ms_steps(tmp_path):
    # written out of order on purpose: the generator must sort by file name
    for name, v in [("b.png", 20), ("a.png", 10), ("c.png", 30)]:
        write_img(tmp_path / name, v)
    frames = list(image_frames(tmp_path))
    assert [t for t, _ in frames] == [0, 33, 66]
    assert [int(f[0, 0, 0]) for _, f in frames] == [10, 20, 30]


def test_image_frames_ignores_other_suffixes_and_is_case_insensitive(tmp_path):
    write_img(tmp_path / "ok.PNG")
    write_img(tmp_path / "ok2.jpeg")
    (tmp_path / "notes.txt").write_text("not an image")
    (tmp_path / "data.csv").write_text("a,b")
    assert len(list(image_frames(tmp_path))) == 2


def test_image_frames_empty_folder_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="no images"):
        list(image_frames(tmp_path))


def test_image_frames_only_non_images_raises(tmp_path):
    (tmp_path / "readme.md").write_text("hi")
    with pytest.raises(FileNotFoundError):
        list(image_frames(tmp_path))


def test_image_frames_skips_unreadable_file_but_keeps_index(tmp_path):
    write_img(tmp_path / "a.png", 1)
    (tmp_path / "b.png").write_bytes(b"garbage, not a png")  # cv2.imread returns None
    write_img(tmp_path / "c.png", 3)
    frames = list(image_frames(tmp_path))
    # the corrupt file is dropped, timestamps still follow the file index
    assert [t for t, _ in frames] == [0, 66]


def test_image_frames_missing_folder(tmp_path):
    with pytest.raises(FileNotFoundError):
        list(image_frames(tmp_path / "nope"))


# ---------- camera_frames with a fake VideoCapture ----------

class FakeCap:
    """Gives `n` frames then fails, like a camera being unplugged."""

    instances: list["FakeCap"] = []
    can_open = True
    n_frames = 3

    def __init__(self, index, backend=None):
        self.index = index
        self.left = self.n_frames
        self.released = False
        FakeCap.instances.append(self)

    def isOpened(self):
        return self.can_open

    def read(self):
        if self.left <= 0:
            return False, None
        self.left -= 1
        frame = np.zeros((2, 3, 3), dtype=np.uint8)
        frame[:, 0] = 255  # left column is white so we can check the mirroring
        return True, frame

    def release(self):
        self.released = True


@pytest.fixture
def fake_camera(monkeypatch):
    FakeCap.instances, FakeCap.can_open, FakeCap.n_frames = [], True, 3
    monkeypatch.setattr(cv2, "VideoCapture", FakeCap)
    return FakeCap


def test_camera_frames_mirrors_and_releases(fake_camera):
    frames = list(camera_frames(0))
    assert len(frames) == 3
    stamps = [t for t, _ in frames]
    assert stamps == sorted(stamps)  # monotonic clock never goes back
    # cv2.flip(frame, 1): the white column moved from the left edge to the right edge
    assert frames[0][1][0, 2, 0] == 255 and frames[0][1][0, 0, 0] == 0
    assert fake_camera.instances[0].released


def test_camera_frames_cannot_open(fake_camera):
    fake_camera.can_open = False
    with pytest.raises(RuntimeError, match="cannot open camera #2"):
        next(camera_frames(2))


def test_camera_frames_released_when_consumer_stops_early(fake_camera):
    gen = camera_frames(0)
    next(gen)
    gen.close()  # what collect.run_camera_session does in its finally block
    assert fake_camera.instances[0].released


def test_is_windows_matches_platform(monkeypatch):
    import platform

    monkeypatch.setattr(platform, "system", lambda: "Windows")
    assert collect._is_windows() is True
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    assert collect._is_windows() is False
