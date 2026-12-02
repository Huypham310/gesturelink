"""Board actions and the gesture -> actions mapping.

An *action* is one board command (servo angle, LED mask, LCD line). A gesture maps to a list of
actions, e.g. ``fist -> [servo 0, led off]``. The default mapping lives in ``configs/actions.json``
and can be changed at runtime through the API.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, field_validator

from gesturelink.data.labels import PROJECT_ROOT, Labels
from gesturelink.serial_client import LCD_ROWS, SERVO_MAX, parse_led_value

DEFAULT_ACTIONS_PATH = PROJECT_ROOT / "configs" / "actions.json"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")  # a typo like "degree" should fail, not be ignored


class ServoAction(_Strict):
    type: Literal["servo"] = "servo"
    degrees: int = Field(strict=True, ge=0, le=SERVO_MAX)


class LedAction(_Strict):
    type: Literal["led"] = "led"
    # on / off / a mask 0-15; stored as the normalized int mask
    value: int | str | bool

    @field_validator("value")
    @classmethod
    def _normalize(cls, v: int | str | bool) -> int:
        return parse_led_value(v)  # ValueError becomes a 422 in the API


class LcdAction(_Strict):
    type: Literal["lcd"] = "lcd"
    row: int = Field(strict=True, ge=0, lt=LCD_ROWS)
    # "{label}" is replaced with the gesture name when the action runs
    text: str = Field(max_length=64)

    @field_validator("text")
    @classmethod
    def _printable(cls, v: str) -> str:
        if not all(0x20 <= ord(c) <= 0x7E for c in v):
            raise ValueError("LCD text must be printable ASCII")
        return v


Action = Annotated[ServoAction | LedAction | LcdAction, Field(discriminator="type")]
_actions_adapter = TypeAdapter(list[Action])


def parse_actions(data: list[dict]) -> list[Action]:
    """Validate raw dicts (from JSON) into action models."""
    return _actions_adapter.validate_python(data)


class UnknownGesture(KeyError):
    """The gesture name is not in the label set."""


class ActionMap:
    """Thread-safe gesture -> actions table, keyed by the names in ``labels``."""

    def __init__(self, labels: Labels, mapping: dict[str, list[Action]] | None = None):
        self.labels = labels
        self._lock = threading.Lock()
        self._map: dict[str, list[Action]] = {n: [] for n in labels.names}
        for name, actions in (mapping or {}).items():
            self.set(name, actions)

    def get(self, gesture: str) -> list[Action]:
        # trả về bản copy để người gọi sửa list không ảnh hưởng bảng gốc
        with self._lock:
            if gesture not in self._map:
                raise UnknownGesture(gesture)
            return list(self._map[gesture])

    def set(self, gesture: str, actions: list[Action]) -> None:
        if gesture not in self.labels.names:
            raise UnknownGesture(gesture)
        with self._lock:
            self._map[gesture] = list(actions)

    def to_dict(self) -> dict[str, list[dict]]:
        with self._lock:
            return {k: [a.model_dump() for a in v] for k, v in self._map.items()}


def load_action_map(labels: Labels, path: str | Path | None = None) -> ActionMap:
    """Read the mapping file. A missing default file just gives an empty mapping."""
    path = Path(path) if path else DEFAULT_ACTIONS_PATH
    if not path.exists():
        if path == DEFAULT_ACTIONS_PATH:
            return ActionMap(labels)
        raise FileNotFoundError(f"actions file not found: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    mapping: dict[str, list[Action]] = {}
    for name, items in raw.get("gestures", {}).items():
        try:
            mapping[name] = parse_actions(items)
        except ValueError as exc:  # pydantic ValidationError is a ValueError
            raise ValueError(f"bad actions for {name!r} in {path}: {exc}") from exc
    unknown = set(mapping) - set(labels.names)
    if unknown:
        raise ValueError(f"actions file has unknown gestures: {sorted(unknown)}")
    return ActionMap(labels, mapping)


__all__ = [
    "Action",
    "ActionMap",
    "LcdAction",
    "LedAction",
    "ServoAction",
    "UnknownGesture",
    "load_action_map",
    "parse_actions",
]
