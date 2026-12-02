"""Debounce for live streams: a gesture only counts after it is seen several frames in a row."""

from __future__ import annotations

from collections import deque


class Stabilizer:
    """Turns noisy per-frame labels into one event per real gesture change.

    A label becomes *stable* after ``window`` identical frames in a row. ``update`` returns the
    label only on the frame where a new stable gesture starts (so the board is commanded once,
    not 30 times a second), otherwise ``None``. Frames without a hand or below the confidence
    threshold are fed in as ``None`` and break the streak.
    """

    def __init__(self, window: int = 3):
        if window < 1:
            raise ValueError("window must be >= 1")
        self.window = window
        self._recent: deque[str | None] = deque(maxlen=window)
        self.current: str | None = None  # last stable gesture that already fired

    def update(self, label: str | None) -> str | None:
        self._recent.append(label)
        if len(self._recent) < self.window:
            return None
        if label is None:
            # hand gone for a whole window: the same gesture may fire again when it returns
            if all(x is None for x in self._recent):
                self.current = None
            return None
        # all frames in the window agree -> stable (cả cửa sổ cùng 1 nhãn thì mới tính)
        # TODO: thử thêm voting theo đa số thay vì bắt buộc liên tiếp
        if all(x == label for x in self._recent) and label != self.current:
            self.current = label
            return label
        return None

    def reset(self) -> None:
        """Forget everything, e.g. when the hand left the frame for a while."""
        self._recent.clear()
        self.current = None
