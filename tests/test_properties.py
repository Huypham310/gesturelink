"""Property-based tests (Hypothesis): invariants that hold for *any* input, not only fixtures."""

import numpy as np
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp
from pydantic import ValidationError

from gesturelink.api.schemas import LandmarksIn
from gesturelink.api.stabilizer import Stabilizer
from gesturelink.data.normalize import (
    MIDDLE_FINGER_MCP,
    WRIST,
    DegenerateHandError,
    mirror_x,
    normalize_batch,
    normalize_landmarks,
    palm_size,
)
from gesturelink.data.schema import (
    CSV_COLUMNS,
    FEATURE_DIM,
    Sample,
    SchemaError,
)

# keep coordinates in a sane MediaPipe-like range; float32 math gets noisy with huge values
coord = st.floats(min_value=-2.0, max_value=2.0, allow_nan=False, allow_infinity=False, width=32)
hands = hnp.arrays(np.float32, (21, 3), elements=coord)
# palm size must not be tiny, otherwise float32 rounding dominates the comparison
# (bàn tay quá nhỏ thì sai số float32 lớn, nên loại bỏ)
MIN_TEST_PALM = 0.05
ATOL = 1e-3


def usable(pts: np.ndarray) -> np.ndarray:
    assume(palm_size(pts) > MIN_TEST_PALM)
    return pts


# ---------------------------------------------------------------- normalization

@given(hands, st.tuples(*[st.floats(-1, 1)] * 3))
def test_normalize_is_translation_invariant(pts, shift):
    pts = usable(pts)
    moved = pts + np.array(shift, dtype=np.float32)
    # shifting the whole hand must not change the features
    np.testing.assert_allclose(
        normalize_landmarks(moved), normalize_landmarks(pts), atol=ATOL
    )


@given(hands, st.floats(0.25, 4.0))
def test_normalize_is_scale_invariant(pts, scale):
    pts = usable(pts)
    # a hand twice as close to the camera looks the same after dividing by palm size
    np.testing.assert_allclose(
        normalize_landmarks(pts * np.float32(scale)), normalize_landmarks(pts), atol=ATOL
    )


@given(hands)
def test_normalized_hand_has_wrist_at_origin_and_unit_palm(pts):
    pts = usable(pts)
    feats = normalize_landmarks(pts).reshape(21, 3)
    assert feats.dtype == np.float32
    np.testing.assert_allclose(feats[WRIST], 0.0, atol=1e-6)
    assert np.linalg.norm(feats[MIDDLE_FINGER_MCP]) == pytest.approx(1.0, abs=1e-4)


@given(hands)
def test_flat_and_nested_inputs_agree(pts):
    pts = usable(pts)
    np.testing.assert_array_equal(
        normalize_landmarks(pts), normalize_landmarks(pts.reshape(63))
    )


@given(hnp.arrays(np.float32, (5, 63), elements=coord))
def test_batch_matches_single_row_normalization(batch):
    feats, valid = normalize_batch(batch)
    assert feats.shape == (5, 63) and valid.shape == (5,)
    for row, ok, out in zip(batch, valid, feats, strict=True):
        # right at the 1e-6 palm-size cutoff the vectorised and scalar norms can round to
        # different sides, so only compare rows clearly above it (sát ngưỡng thì bỏ qua)
        if ok and palm_size(row) > 1e-4:
            np.testing.assert_allclose(out, normalize_landmarks(row), atol=1e-4)
        elif not ok:
            assert not out.any()  # invalid rows come back as zeros


@given(hands)
def test_mirror_x_twice_is_identity_and_keeps_y_z(pts):
    pts = usable(pts)
    feats = normalize_landmarks(pts)
    once = mirror_x(feats)
    np.testing.assert_array_equal(mirror_x(once), feats)
    np.testing.assert_array_equal(once.reshape(21, 3)[:, 1:], feats.reshape(21, 3)[:, 1:])


@given(hands)
def test_collapsed_palm_always_raises(pts):
    pts = pts.copy()
    pts[MIDDLE_FINGER_MCP] = pts[WRIST]  # wrist and knuckle on the same point
    with pytest.raises(DegenerateHandError):
        normalize_landmarks(pts)


# ---------------------------------------------------------------- schema

finite = st.floats(-5, 5, allow_nan=False, allow_infinity=False, width=32)


@given(
    hnp.arrays(np.float32, (21, 3), elements=finite),
    st.sampled_from(["Left", "Right"]),
    st.integers(0, 6),
    st.integers(0, 10**9),
)
def test_sample_csv_row_roundtrip(pts, hand, label_id, ts):
    sample = Sample("fist", label_id, "sess", ts, hand, pts)
    row = dict(zip(CSV_COLUMNS, sample.to_row(), strict=True))
    back = Sample.from_row(row)
    assert (back.label, back.label_id, back.timestamp_ms, back.handedness) == (
        "fist", label_id, ts, hand,
    )
    # the CSV keeps 6 decimals
    np.testing.assert_allclose(back.landmarks, pts, atol=1e-5)


@given(st.integers(0, 200).filter(lambda n: n != FEATURE_DIM))
def test_sample_rejects_wrong_value_count(n):
    with pytest.raises(SchemaError):
        Sample("fist", 1, "s", 0, "Left", np.zeros(n))


@given(st.integers(0, FEATURE_DIM - 1), st.sampled_from([np.nan, np.inf, -np.inf]))
def test_sample_rejects_non_finite_values(idx, bad):
    arr = np.zeros(FEATURE_DIM)
    arr[idx] = bad
    with pytest.raises(SchemaError):
        Sample("fist", 1, "s", 0, "Right", arr)


@given(st.text(max_size=8).filter(lambda s: s not in ("Left", "Right")))
def test_sample_rejects_unknown_handedness(hand):
    with pytest.raises(SchemaError):
        Sample("fist", 1, "s", 0, hand, np.zeros(FEATURE_DIM))


@given(hnp.arrays(np.float64, (21, 3), elements=finite), st.booleans())
def test_api_landmarks_accept_both_layouts(pts, flat):
    payload = pts.reshape(63).tolist() if flat else pts.tolist()
    parsed = LandmarksIn(landmarks=payload)
    out = parsed.as_array()
    assert out.shape == (21, 3)
    np.testing.assert_allclose(out, pts, atol=1e-5)


@given(st.lists(finite, max_size=130).filter(lambda v: len(v) != FEATURE_DIM))
def test_api_landmarks_reject_wrong_length(values):
    with pytest.raises(ValidationError):
        LandmarksIn(landmarks=values)


@given(st.integers(0, FEATURE_DIM - 1), st.sampled_from([float("nan"), float("inf")]))
def test_api_landmarks_reject_non_finite(idx, bad):
    values = [0.0] * FEATURE_DIM
    values[idx] = bad
    with pytest.raises(ValidationError):
        LandmarksIn(landmarks=values)


# ---------------------------------------------------------------- stabilizer

labels_seq = st.lists(st.sampled_from([None, "fist", "peace", "ok"]), max_size=60)


@given(st.integers(1, 6), labels_seq)
def test_stabilizer_fires_only_after_window_identical_frames(window, seq):
    stab = Stabilizer(window)
    for i, label in enumerate(seq):
        fired = stab.update(label)
        if fired is not None:
            # an event means: a real label, and the last `window` frames all agree with it
            assert fired == label
            assert i + 1 >= window
            assert seq[i + 1 - window : i + 1] == [label] * window


@given(st.integers(1, 6), labels_seq)
def test_stabilizer_never_fires_same_label_twice_in_a_row(window, seq):
    stab = Stabilizer(window)
    events = [e for e in (stab.update(x) for x in seq) if e is not None]
    # without a gap (a full window of None) the same gesture can't fire again
    # (nếu giữ nguyên tư thế thì chỉ bắn 1 lần)
    for a, b in zip(events, events[1:], strict=False):
        assert a != b or None in seq


@given(st.integers(1, 6), st.sampled_from(["fist", "peace", "ok"]), st.integers(1, 40))
def test_stabilizer_holding_a_pose_fires_exactly_once(window, label, n):
    stab = Stabilizer(window)
    events = [stab.update(label) for _ in range(n)]
    assert events.count(label) == (1 if n >= window else 0)
    if n >= window:
        assert events[window - 1] == label  # on the first frame the window is full


@given(st.integers(1, 6), labels_seq)
def test_stabilizer_reset_forgets_state(window, seq):
    stab = Stabilizer(window)
    for x in seq:
        stab.update(x)
    stab.reset()
    assert stab.current is None
    # after a reset, a held pose behaves like a brand-new stream
    assert [stab.update("fist") for _ in range(window)][-1] == "fist"


@given(st.integers(max_value=0, min_value=-10))
def test_stabilizer_rejects_bad_window(window):
    with pytest.raises(ValueError):
        Stabilizer(window)


@settings(max_examples=50)
@given(st.integers(1, 5), st.sampled_from(["fist", "ok"]))
def test_stabilizer_refires_after_hand_leaves(window, label):
    stab = Stabilizer(window)
    first = [stab.update(label) for _ in range(window)]
    gap = [stab.update(None) for _ in range(window)]  # hand gone for a full window
    second = [stab.update(label) for _ in range(window)]
    assert first[-1] == label and second[-1] == label
    assert all(x is None for x in gap)
