"""CLI branches the happy-path tests skip: predict output modes, collect, board failures, serve."""

import numpy as np
import pytest

from gesturelink import cli
from gesturelink.data.io import read_samples, write_samples
from gesturelink.data.schema import Sample
from gesturelink.data.synthesize import synthesize_samples


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory, fixture_csv):
    """Tiny model trained through the CLI itself (a few epochs is enough for these tests)."""
    root = tmp_path_factory.mktemp("cli_model")
    assert cli.main(["prepare", "--input", str(fixture_csv), "--out-dir", str(root / "p")]) == 0
    code = cli.main([
        "train", "--data", str(root / "p" / "dataset.npz"),
        "--out-dir", str(root / "m"), "--epochs", "5",
    ])
    assert code == 0
    return root / "m" / "gesturelink.pt"


# ---------- predict ----------

def test_predict_verbose_prints_every_row(checkpoint, fixture_csv, capsys):
    capsys.readouterr()
    args = ["predict", "--input", str(fixture_csv), "--checkpoint", str(checkpoint), "-v"]
    assert cli.main([*args, "--limit", "6"]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    # 6 per-row lines (ok / BAD) + the summary
    assert len(lines) == 7
    assert all(line.startswith(("ok ", "BAD")) for line in lines[:-1])
    assert "correct" in lines[-1]


def test_predict_counts_degenerate_rows_as_skipped(checkpoint, tmp_path, capsys):
    hand = synthesize_samples(cli_labels(), per_class=1, seed=0)[0]
    flat = np.array(hand.landmarks, copy=True)
    flat[9] = flat[0]  # wrist == middle knuckle -> no palm size
    bad = Sample(hand.label, hand.label_id, "s", 0, hand.handedness, flat)
    csv_path = tmp_path / "mixed.csv"
    write_samples(csv_path, [hand, bad])
    capsys.readouterr()
    assert cli.main(["predict", "--input", str(csv_path), "--checkpoint", str(checkpoint)]) == 0
    assert ", 1 skipped" in capsys.readouterr().out


def test_predict_with_no_rows_returns_1(checkpoint, tmp_path, capsys):
    from gesturelink.data.schema import CSV_COLUMNS

    empty = tmp_path / "empty.csv"
    empty.write_text(",".join(CSV_COLUMNS) + "\n")  # header only
    assert cli.main(["predict", "--input", str(empty), "--checkpoint", str(checkpoint)]) == 1
    assert "no samples" in capsys.readouterr().out


def cli_labels():
    from gesturelink.data.labels import load_labels

    return load_labels()


# ---------- collect ----------

class FakeExtractor:
    """HandExtractor stand-in: 'finds' a fixed hand in every frame, or nothing at all."""

    hand = None

    def __init__(self, model_path):
        self.model_path = model_path

    def __call__(self, frame):
        return None if self.hand is None else (self.hand, "Right")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return None


@pytest.fixture
def image_dir(tmp_path):
    import cv2

    folder = tmp_path / "imgs"
    folder.mkdir()
    for i in range(4):
        cv2.imwrite(str(folder / f"{i}.png"), np.zeros((4, 4, 3), dtype=np.uint8))
    return folder


def test_collect_from_images_saves_rows(monkeypatch, image_dir, tmp_path, capsys):
    import gesturelink.data.landmarks as lm

    FakeExtractor.hand = synthesize_samples(cli_labels(), per_class=1, seed=0)[0].landmarks
    monkeypatch.setattr(lm, "HandExtractor", FakeExtractor)
    out_dir = tmp_path / "raw"
    code = cli.main([
        "collect", "--label", "fist", "--images", str(image_dir),
        "--out-dir", str(out_dir), "--session", "t1", "--samples", "3",
    ])
    assert code == 0
    assert "fist: saved 3 samples" in capsys.readouterr().out
    rows = read_samples(out_dir / "t1.csv")
    assert len(rows) == 3 and {r.session_id for r in rows} == {"t1"}


def test_collect_without_detections_exits_1(monkeypatch, image_dir, tmp_path, capsys):
    import gesturelink.data.landmarks as lm

    FakeExtractor.hand = None  # no hand in any photo
    monkeypatch.setattr(lm, "HandExtractor", FakeExtractor)
    code = cli.main([
        "collect", "--label", "ok", "--images", str(image_dir), "--out-dir", str(tmp_path / "r"),
    ])
    assert code == 1
    assert "saved 0 samples (0/4 frames had a hand)" in capsys.readouterr().out


def test_collect_camera_mode_passes_options_through(monkeypatch, tmp_path, capsys):
    import gesturelink.data.collect as collect

    seen = {}

    def fake_session(label, labels, out_path, model, session, **kw):
        seen.update(label=label, out_path=out_path, session=session, **kw)
        return collect.CollectStats(frames_seen=10, frames_with_hand=9, saved=5)

    monkeypatch.setattr(collect, "run_camera_session", fake_session)
    code = cli.main([
        "collect", "--label", "peace", "--session", "s9", "--camera", "2", "--samples", "5",
        "--interval-ms", "50", "--countdown", "0", "--no-preview", "--out-dir", str(tmp_path),
    ])
    assert code == 0
    assert seen["camera_index"] == 2 and seen["max_samples"] == 5
    assert seen["min_interval_ms"] == 50 and seen["countdown_s"] == 0
    assert seen["preview"] is False  # --no-preview turns the window off
    assert "9/10 frames had a hand" in capsys.readouterr().out


# ---------- board failure paths ----------

def test_board_without_any_port(monkeypatch, capsys):
    import gesturelink.serial_client as sc

    monkeypatch.setattr(sc, "find_board_port", lambda: None)
    assert cli.main(["board", "ping"]) == 1
    assert "no Arduino found" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("exc_name", "message", "code"),
    [
        ("ProtocolError", "unexpected reply", 1),
        ("BoardTimeout", "is the right port selected", 1),
    ],
)
def test_board_maps_client_errors_to_exit_codes(monkeypatch, capsys, exc_name, message, code):
    import gesturelink.serial_client as sc

    class Exploding:
        def __init__(self, *a, **kw):
            pass

        def __enter__(self):
            raise getattr(sc, exc_name)("boom")

        def __exit__(self, *exc):
            return None

    monkeypatch.setattr(sc, "BoardClient", Exploding)
    assert cli.main(["board", "--port", "X", "ping"]) == code
    assert message in capsys.readouterr().out


def test_board_port_busy(monkeypatch, capsys):
    import gesturelink.serial_client as sc

    class Busy:
        def __init__(self, *a, **kw):
            raise PermissionError("port is in use")

    monkeypatch.setattr(sc, "BoardClient", Busy)
    assert cli.main(["board", "--port", "COM9", "ping"]) == 1
    assert "cannot open COM9" in capsys.readouterr().out


# ---------- serve ----------

def test_serve_reports_startup_errors(monkeypatch, capsys):
    import gesturelink.api as api

    def bad_app(*a, **kw):
        raise FileNotFoundError("checkpoint missing")

    monkeypatch.setattr(api, "create_app", bad_app)
    assert cli.main(["serve", "--checkpoint", "nope.pt"]) == 1
    assert "cannot start the API: checkpoint missing" in capsys.readouterr().out


def test_serve_builds_app_and_runs_uvicorn(monkeypatch, capsys):
    import uvicorn

    import gesturelink.api as api

    calls = {}
    monkeypatch.setattr(
        api, "create_app", lambda *a, **kw: calls.update(create=kw) or "APP"
    )
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: calls.update(app=app, run=kw))
    code = cli.main(["serve", "--board", "mock", "--port", "9001", "--min-confidence", "0.8"])
    assert code == 0
    assert calls["app"] == "APP"
    assert calls["create"]["board_port"] == "mock" and calls["create"]["min_confidence"] == 0.8
    assert calls["run"]["port"] == 9001
    assert "http://127.0.0.1:9001/docs" in capsys.readouterr().out


def test_serve_board_none_means_no_board(monkeypatch):
    import uvicorn

    import gesturelink.api as api

    calls = {}
    monkeypatch.setattr(api, "create_app", lambda *a, **kw: calls.update(kw) or "APP")
    monkeypatch.setattr(uvicorn, "run", lambda *a, **kw: None)
    cli.main(["serve"])
    assert calls["board_port"] is None  # the string "none" is translated to None
