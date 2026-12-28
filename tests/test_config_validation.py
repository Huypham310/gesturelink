"""Config / label file validation and the interactive camera session (with cv2 faked)."""

import json

import cv2
import numpy as np
import pytest

from gesturelink.data import collect
from gesturelink.data.io import read_samples
from gesturelink.data.labels import load_labels
from gesturelink.data.schema import SchemaError
from gesturelink.data.synthesize import synthesize_samples
from gesturelink.model.train import TrainConfig, load_config

# ---------- labels.json ----------

def write_labels(path, ids_and_names):
    gestures = [{"id": i, "name": n, "description": f"{n} d"} for i, n in ids_and_names]
    path.write_text(json.dumps({"gestures": gestures}), encoding="utf-8")
    return path


def test_load_labels_sorts_by_id(tmp_path):
    p = write_labels(tmp_path / "l.json", [(1, "b"), (0, "a"), (2, "c")])
    labels = load_labels(p)
    assert labels.names == ("a", "b", "c")
    assert labels.id_of("c") == 2 and labels.name_of(1) == "b"


def test_load_labels_rejects_gaps_and_duplicates(tmp_path):
    with pytest.raises(SchemaError, match="no gaps"):
        load_labels(write_labels(tmp_path / "gap.json", [(0, "a"), (2, "b")]))
    with pytest.raises(SchemaError, match="duplicate"):
        load_labels(write_labels(tmp_path / "dup.json", [(0, "a"), (1, "a")]))


def test_load_labels_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="labels file not found"):
        load_labels(tmp_path / "nope.json")


def test_label_lookups_fail_loudly(labels):
    with pytest.raises(SchemaError, match="unknown label"):
        labels.id_of("wave")
    with pytest.raises(SchemaError, match="out of range"):
        labels.name_of(99)
    with pytest.raises(SchemaError, match="row says 3"):
        labels.check_pair("fist", 3)
    labels.check_pair("fist", 1)  # matching pair is fine


# ---------- train config ----------

@pytest.mark.parametrize(
    "bad",
    [
        {"epochs": 0},
        {"batch_size": 0},
        {"lr": 0.0},
        {"lr": -1e-3},
        {"mirror_prob": 1.5},
        {"mirror_prob": -0.1},
        {"noise_std": -0.5},
    ],
)
def test_train_config_validate_rejects(bad):
    with pytest.raises(ValueError):
        TrainConfig(**bad).validate()


def test_train_config_defaults_are_valid():
    TrainConfig().validate()


def test_load_config_rejects_unknown_keys(tmp_path):
    p = tmp_path / "t.json"
    p.write_text(json.dumps({"epochs": 3, "learning_rate": 0.1}))
    with pytest.raises(ValueError, match="unknown config keys"):
        load_config(p)


def test_load_config_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "nope.json")


def test_load_config_none_overrides_are_ignored(tmp_path):
    p = tmp_path / "t.json"
    p.write_text(json.dumps({"epochs": 3, "seed": 5}))
    cfg = load_config(p, epochs=None, seed=9)
    assert cfg.epochs == 3 and cfg.seed == 9


# ---------- run_camera_session with fake cv2 + fake extractor ----------

class FakeCap:
    def __init__(self, index, backend=None):
        self.n = 0

    def isOpened(self):
        return True

    def read(self):
        self.n += 1
        return (self.n <= 40), np.zeros((48, 64, 3), dtype=np.uint8)

    def release(self):
        pass


class FakeHandExtractor:
    hand = None

    def __init__(self, model_path):
        pass

    def __call__(self, frame):
        return self.hand, "Left"

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return None


@pytest.fixture
def fake_session_env(monkeypatch):
    import gesturelink.data.landmarks as lm

    shown = []
    monkeypatch.setattr(cv2, "VideoCapture", FakeCap)
    monkeypatch.setattr(cv2, "imshow", lambda name, img: shown.append(img.shape))
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: shown.append("closed"))
    monkeypatch.setattr(lm, "HandExtractor", FakeHandExtractor)
    FakeHandExtractor.hand = synthesize_samples(load_labels(), per_class=1, seed=0)[0].landmarks
    return shown


def test_camera_session_with_preview_stops_on_q(fake_session_env, monkeypatch, labels, tmp_path):
    keys = iter([-1] * 4 + [ord("q")])  # user presses q on the 5th frame
    monkeypatch.setattr(cv2, "waitKey", lambda ms: next(keys))
    stats = collect.run_camera_session(
        "fist", labels, tmp_path / "s.csv", "model.task", "sess",
        countdown_s=0, min_interval_ms=0, max_samples=100,
    )
    assert stats.frames_seen == 5
    assert stats.saved == 5
    assert fake_session_env[-1] == "closed"  # window destroyed even though we left early
    assert len(read_samples(tmp_path / "s.csv")) == 5


def test_camera_session_countdown_saves_nothing(fake_session_env, monkeypatch, labels, tmp_path):
    monkeypatch.setattr(cv2, "waitKey", lambda ms: -1)
    # a long countdown: every frame is ignored, so the camera just runs out of frames
    stats = collect.run_camera_session(
        "ok", labels, tmp_path / "s.csv", "model.task", "sess",
        countdown_s=60, min_interval_ms=0,
    )
    assert stats.frames_seen == 40 and stats.saved == 0


def test_camera_session_without_preview_never_opens_a_window(
    fake_session_env, labels, tmp_path
):
    stats = collect.run_camera_session(
        "peace", labels, tmp_path / "s.csv", "model.task", "sess",
        countdown_s=0, min_interval_ms=0, max_samples=7, preview=False,
    )
    assert stats.saved == 7
    assert fake_session_env == []  # no imshow, no destroyAllWindows
