import os
from pathlib import Path

import pytest
from hypothesis import HealthCheck, settings

from gesturelink.data.labels import load_labels

FIXTURE_DIR = Path(__file__).parent / "fixtures" / "landmarks"

# no per-example deadline: shared CI runners are slow and a timing failure says nothing about
# the property itself (deadline làm test flaky trên máy chậm)
settings.register_profile(
    "default", deadline=None, max_examples=100, suppress_health_check=[HealthCheck.too_slow]
)
settings.load_profile("default")


def pytest_collection_modifyitems(config, items):
    """Auto-skip tests that need hardware unless the matching env var is set."""
    # tests marked `board` need real hardware (or the Wokwi simulator): opt in with
    # GESTURELINK_PORT=COM3 (or rfc2217://localhost:4000) so CI and normal runs skip them
    skip_board = pytest.mark.skip(reason="set GESTURELINK_PORT to run live board tests")
    # same idea for a real webcam: GESTURELINK_CAMERA=1 (chỉ chạy khi có webcam thật)
    skip_camera = pytest.mark.skip(reason="set GESTURELINK_CAMERA=1 to run webcam tests")
    has_board = bool(os.environ.get("GESTURELINK_PORT"))
    has_camera = os.environ.get("GESTURELINK_CAMERA") == "1"
    for item in items:
        if "board" in item.keywords and not has_board:
            item.add_marker(skip_board)
        if "camera" in item.keywords and not has_camera:
            item.add_marker(skip_camera)


@pytest.fixture(scope="session")
def labels():
    return load_labels()


@pytest.fixture(scope="session")
def fixture_csv() -> Path:
    # 140 synthetic rows (20 per gesture), made with `gesturelink synthesize --seed 7`
    return FIXTURE_DIR / "samples.csv"
