"""Request and response models for the HTTP / WebSocket API."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator

from gesturelink.api.actions import Action
from gesturelink.data.schema import FEATURE_DIM, NUM_COORDS, NUM_LANDMARKS


class LandmarksIn(BaseModel):
    """One hand as raw MediaPipe landmarks: 21 x [x, y, z] or a flat list of 63 numbers."""

    model_config = ConfigDict(extra="forbid")

    landmarks: list[list[float]] | list[float]
    handedness: Literal["Left", "Right"] | None = None

    @field_validator("landmarks")
    @classmethod
    def _check_shape(cls, v: list) -> list:
        arr = np.asarray(v, dtype=np.float64)
        if arr.size != FEATURE_DIM:
            raise ValueError(
                f"expected {NUM_LANDMARKS}x{NUM_COORDS} = {FEATURE_DIM} values, got {arr.size}"
            )
        if arr.ndim == 2 and arr.shape != (NUM_LANDMARKS, NUM_COORDS):
            raise ValueError(f"expected shape ({NUM_LANDMARKS}, {NUM_COORDS}), got {arr.shape}")
        # json.loads accepts NaN / Infinity literals, so check explicitly
        if not np.isfinite(arr).all():
            raise ValueError("landmarks contain NaN or inf")
        return v

    def as_array(self) -> np.ndarray:
        """(21, 3) float32 array, whichever of the two input layouts was used."""
        return np.asarray(self.landmarks, dtype=np.float32).reshape(NUM_LANDMARKS, NUM_COORDS)


class PredictRequest(LandmarksIn):
    execute: bool = Field(False, description="also send the mapped actions to the board")


class ActionResultOut(BaseModel):
    action: dict[str, Any]
    reply: str


class PredictResponse(BaseModel):
    label: str
    label_id: int
    confidence: float
    probabilities: dict[str, float]
    # False when confidence < the server's min_confidence: nothing is sent to the board
    accepted: bool
    latency_ms: float = Field(description="time spent in preprocessing + the network")
    executed: list[ActionResultOut] = []


class GestureOut(BaseModel):
    id: int
    name: str
    description: str
    actions: list[dict[str, Any]]


class ActionsBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    actions: list[Action]


class BoardConnectRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    port: str | None = Field(None, description="COM3, /dev/ttyACM0, rfc2217://... (None = auto)")
    mock: bool = Field(False, description="use the built-in fake board instead of a serial port")


class BoardInfo(BaseModel):
    connected: bool
    mock: bool
    port: str | None


class BoardStatusOut(BaseModel):
    servo: int
    led: int
    uptime_ms: int


class HealthOut(BaseModel):
    status: Literal["ok"]
    version: str
    model_loaded: bool
    num_labels: int
    val_accuracy: float | None
    min_confidence: float
    board: BoardInfo
