"""Board access for the API: a mock board for when nothing is plugged in, and a thread-safe manager.

FastAPI runs sync endpoints in a thread pool, but one serial port can only handle one
command at a time, so every board call goes through ``BoardManager``'s lock.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

from gesturelink.api.actions import Action, LcdAction, LedAction, ServoAction
from gesturelink.serial_client import (
    LCD_COLS,
    BoardClient,
    BoardStatus,
    Reply,
    encode_lcd,
    encode_led,
    encode_ping,
    encode_servo,
    find_board_port,
    parse_reply,
)

MOCK_PORT = "mock"


class BoardUnavailable(RuntimeError):
    """No board is connected (or the port could not be opened)."""


class Board(Protocol):
    """The part of ``BoardClient`` the API uses, so a mock can stand in for it."""

    def ping(self) -> Reply: ...
    def servo(self, degrees: int) -> Reply: ...
    def led(self, value: int | str | bool) -> Reply: ...
    def lcd(self, row: int, text: str) -> Reply: ...
    def status(self) -> BoardStatus: ...
    def close(self) -> None: ...


@dataclass
class MockBoard:
    """Pretends to be the Arduino: same validation as the real client, no serial port.

    Every command line that "would have been sent" is kept in ``sent`` so tests (and the demo
    mode of the dashboard) can see what happened.
    """

    servo_deg: int = 0
    led_mask: int = 0
    lcd_rows: list[str] = field(default_factory=lambda: ["", ""])
    sent: list[str] = field(default_factory=list)
    _t0: float = field(default_factory=time.monotonic, repr=False)

    def _send(self, data: bytes, reply: str) -> Reply:
        self.sent.append(data.decode("ascii").strip())
        return parse_reply(reply)

    def ping(self) -> Reply:
        return self._send(encode_ping(), "OK PONG gesturelink mock")

    def servo(self, degrees: int) -> Reply:
        data = encode_servo(degrees)  # raises ValueError on a bad angle, like the real client
        self.servo_deg = degrees
        return self._send(data, f"OK SERVO {degrees}")

    def led(self, value: int | str | bool) -> Reply:
        data = encode_led(value)
        self.led_mask = int(data.split()[1])
        return self._send(data, f"OK LED {self.led_mask}")

    def lcd(self, row: int, text: str) -> Reply:
        data = encode_lcd(row, text)
        self.lcd_rows[row] = text[:LCD_COLS]  # the real display cuts at 16 chars too
        return self._send(data, f"OK LCD {row}")

    def status(self) -> BoardStatus:
        uptime = int((time.monotonic() - self._t0) * 1000)
        self.sent.append("STATUS")
        return BoardStatus(self.servo_deg, self.led_mask, uptime)

    def close(self) -> None:
        pass


@dataclass
class ActionResult:
    """What one action did on the board."""

    action: dict[str, Any]
    reply: str


def run_action(board: Board, action: Action, label: str = "") -> ActionResult:
    """Send one action. ``{label}`` in LCD text is replaced with the gesture name."""
    if isinstance(action, ServoAction):
        reply = board.servo(action.degrees)
    elif isinstance(action, LedAction):
        reply = board.led(action.value)
    elif isinstance(action, LcdAction):
        reply = board.lcd(action.row, action.text.replace("{label}", label))
    else:  # pragma: no cover - the union is closed
        raise TypeError(f"unknown action {action!r}")
    return ActionResult(action.model_dump(), reply.raw)


class BoardManager:
    """Owns the (optional) board connection for the whole app.

    ``client_factory(port)`` must return an *opened* board; the default builds a real
    ``BoardClient``. Tests pass a factory that returns a ``MockBoard`` or a fake-serial client.
    """

    def __init__(self, client_factory: Callable[[str], Board] | None = None):
        self._factory = client_factory or self._open_real
        self._lock = threading.Lock()
        self._board: Board | None = None
        self.port: str | None = None

    @staticmethod
    def _open_real(port: str) -> Board:
        return BoardClient(port).open()

    @property
    def connected(self) -> bool:
        return self._board is not None

    @property
    def is_mock(self) -> bool:
        return isinstance(self._board, MockBoard)

    def connect(self, port: str | None = None) -> str:
        """Open ``port`` (``"mock"`` = fake board, ``None`` = auto-detect). Returns the port."""
        with self._lock:
            self._close_locked()
            if port == MOCK_PORT:
                self._board = MockBoard()
                self.port = MOCK_PORT
                return MOCK_PORT
            port = port or find_board_port()
            if port is None:
                raise BoardUnavailable("no Arduino found, plug it in or pass a port")
            try:
                self._board = self._factory(port)
            except OSError as exc:  # port busy / missing; serial.SerialException is an OSError
                raise BoardUnavailable(f"cannot open {port}: {exc}") from exc
            self.port = port
            return port

    def disconnect(self) -> None:
        with self._lock:
            self._close_locked()

    def _close_locked(self) -> None:
        if self._board is not None:
            try:
                self._board.close()
            finally:
                self._board = None
                self.port = None

    def execute(self, actions: list[Action], label: str = "") -> list[ActionResult]:
        """Run actions in order under the lock. All-or-nothing on connection state only."""
        # giữ lock suốt cả danh sách lệnh để 2 request không chen vào giữa
        with self._lock:
            if self._board is None:
                raise BoardUnavailable("board is not connected")
            return [run_action(self._board, a, label) for a in actions]

    def status(self) -> BoardStatus:
        with self._lock:
            if self._board is None:
                raise BoardUnavailable("board is not connected")
            return self._board.status()

    def ping(self) -> str:
        with self._lock:
            if self._board is None:
                raise BoardUnavailable("board is not connected")
            return self._board.ping().raw

    def info(self) -> dict[str, Any]:
        return {"connected": self.connected, "mock": self.is_mock, "port": self.port}
