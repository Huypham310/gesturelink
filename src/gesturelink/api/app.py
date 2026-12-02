"""FastAPI app: gesture prediction over HTTP / WebSocket plus control of the Arduino board.

Run it with ``gesturelink serve`` (or ``uvicorn gesturelink.api.app:app_from_env --factory``).
The model and the board are both optional at start-up: without a checkpoint the prediction
endpoints answer 503, without a board the ``execute`` options answer 409. That keeps the API
usable on a laptop with no webcam, no Arduino and no trained model yet.
"""

from __future__ import annotations

import json
import logging
import os
import time
from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool

from gesturelink import __version__
from gesturelink.api.actions import (
    Action,
    ActionMap,
    UnknownGesture,
    load_action_map,
)
from gesturelink.api.board import MOCK_PORT, Board, BoardManager, BoardUnavailable
from gesturelink.api.schemas import (
    ActionResultOut,
    ActionsBody,
    BoardConnectRequest,
    BoardInfo,
    BoardStatusOut,
    GestureOut,
    HealthOut,
    LandmarksIn,
    PredictRequest,
    PredictResponse,
)
from gesturelink.api.stabilizer import Stabilizer
from gesturelink.data.labels import Labels, load_labels
from gesturelink.model.predict import GesturePredictor, Prediction
from gesturelink.serial_client import BoardError, BoardTimeout, ProtocolError

log = logging.getLogger("gesturelink.api")

DEFAULT_CHECKPOINT = "models/gesturelink.pt"
DEFAULT_MIN_CONFIDENCE = 0.6
# the React dev servers (Vite / CRA) that will call this API from the browser
DEFAULT_CORS_ORIGINS = ["http://localhost:5173", "http://127.0.0.1:5173", "http://localhost:3000"]


def create_app(
    checkpoint: str | Path | None = DEFAULT_CHECKPOINT,
    *,
    board_port: str | None = None,
    labels_path: str | Path | None = None,
    actions_path: str | Path | None = None,
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
    board_factory: Callable[[str], Board] | None = None,
    predictor: GesturePredictor | None = None,
    cors_origins: list[str] | None = None,
) -> FastAPI:
    """Build the app.

    ``board_port``: ``None`` = start without a board, ``"auto"`` = detect an Arduino,
    ``"mock"`` = fake board, anything else = a serial port / URL. A board that fails to open at
    start-up is only logged; connect later with ``POST /board/connect``.
    ``predictor`` lets tests pass a ready model instead of a checkpoint path.
    """
    if not 0.0 <= min_confidence <= 1.0:
        raise ValueError("min_confidence must be between 0 and 1")
    labels: Labels = load_labels(labels_path)
    if predictor is None and checkpoint and Path(checkpoint).exists():
        predictor = GesturePredictor(checkpoint)
    elif predictor is None:
        log.warning("no checkpoint at %s, prediction endpoints will answer 503", checkpoint)
    if predictor is not None and predictor.labels != list(labels.names):
        # a model trained with another label set would silently map to wrong gestures
        raise ValueError(
            f"checkpoint labels {predictor.labels} do not match configs labels {list(labels.names)}"
        )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if board_port:
            try:
                port = app.state.board.connect(None if board_port == "auto" else board_port)
                log.info("board connected on %s", port)
            except BoardUnavailable as exc:
                log.warning("starting without a board: %s", exc)
        yield
        app.state.board.disconnect()

    app = FastAPI(
        title="GestureLink API",
        version=__version__,
        description="Hand gesture classification and Arduino control.",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins if cors_origins is not None else DEFAULT_CORS_ORIGINS,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.labels = labels
    app.state.predictor = predictor
    app.state.actions = load_action_map(labels, actions_path)
    app.state.board = BoardManager(board_factory)
    app.state.min_confidence = min_confidence

    _register_error_handlers(app)
    _register_routes(app)
    return app


def app_from_env() -> FastAPI:
    """Factory for ``uvicorn --factory``: settings come from environment variables."""
    return create_app(
        os.environ.get("GESTURELINK_CHECKPOINT", DEFAULT_CHECKPOINT),
        board_port=os.environ.get("GESTURELINK_PORT") or None,
        actions_path=os.environ.get("GESTURELINK_ACTIONS") or None,
        min_confidence=float(os.environ.get("GESTURELINK_MIN_CONF", DEFAULT_MIN_CONFIDENCE)),
    )


# ------------------------------------------------------------------ helpers


def _register_error_handlers(app: FastAPI) -> None:
    """Map board / lookup failures to sensible HTTP codes instead of a 500."""

    def handler(status: int, detail_fn: Callable[[Exception], str] = str):
        async def _h(request: Request, exc: Exception) -> JSONResponse:
            return JSONResponse({"detail": detail_fn(exc)}, status_code=status)

        return _h

    async def validation_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
        # The default handler echoes the offending input back. For NaN that cannot be
        # serialized to JSON (-> 500), so we drop input/ctx and keep loc + msg.
        # bỏ 'input' và 'ctx' vì NaN không encode được thành JSON
        errors = [{k: e[k] for k in ("type", "loc", "msg")} for e in exc.errors()]
        return JSONResponse({"detail": errors}, status_code=422)

    app.add_exception_handler(RequestValidationError, validation_handler)
    app.add_exception_handler(BoardUnavailable, handler(409))
    app.add_exception_handler(UnknownGesture, handler(404, lambda e: f"unknown gesture {e}"))
    app.add_exception_handler(BoardError, handler(502))  # firmware said ERR <code>
    app.add_exception_handler(ProtocolError, handler(502))
    app.add_exception_handler(BoardTimeout, handler(504))


def _need_predictor(app: FastAPI) -> GesturePredictor:
    if app.state.predictor is None:
        raise HTTPException(503, "no model loaded, train one first (gesturelink train)")
    return app.state.predictor


def _classify(app: FastAPI, body: LandmarksIn) -> tuple[Prediction | None, float]:
    """Run the model on one hand. Returns (prediction or None, latency in ms)."""
    predictor = _need_predictor(app)
    t0 = time.perf_counter()
    pred = predictor.predict(body.as_array(), body.handedness)
    return pred, (time.perf_counter() - t0) * 1000.0


def _run_gesture(app: FastAPI, label: str) -> list[ActionResultOut]:
    """Send the actions mapped to ``label`` (blocking serial I/O, call from a thread)."""
    actions = app.state.actions.get(label)
    results = app.state.board.execute(actions, label)
    return [ActionResultOut(action=r.action, reply=r.reply) for r in results]


def _response(pred: Prediction, ms: float, accepted: bool, executed=None) -> PredictResponse:
    return PredictResponse(
        label=pred.label,
        label_id=pred.label_id,
        confidence=round(pred.confidence, 4),
        probabilities=pred.probabilities,
        accepted=accepted,
        latency_ms=round(ms, 3),
        executed=executed or [],
    )


# ------------------------------------------------------------------- routes


def _register_routes(app: FastAPI) -> None:
    @app.get("/health", response_model=HealthOut, tags=["meta"])
    def health(request: Request) -> HealthOut:
        st = request.app.state
        return HealthOut(
            status="ok",
            version=__version__,
            model_loaded=st.predictor is not None,
            num_labels=len(st.labels),
            val_accuracy=st.predictor.val_accuracy if st.predictor else None,
            min_confidence=st.min_confidence,
            board=BoardInfo(**st.board.info()),
        )

    @app.get("/labels", response_model=list[str], tags=["gestures"])
    def list_labels(request: Request) -> list[str]:
        """Class names in id order (index = label_id)."""
        return list(request.app.state.labels.names)

    @app.get("/gestures", response_model=list[GestureOut], tags=["gestures"])
    def list_gestures(request: Request) -> list[GestureOut]:
        """Every gesture with its description and the board actions mapped to it."""
        st = request.app.state
        table = st.actions.to_dict()
        return [
            GestureOut(id=i, name=n, description=d, actions=table[n])
            for i, (n, d) in enumerate(zip(st.labels.names, st.labels.descriptions, strict=False))
        ]

    @app.get("/mapping", tags=["gestures"])
    def get_mapping(request: Request) -> dict[str, list[dict]]:
        return request.app.state.actions.to_dict()

    @app.put("/mapping/{gesture}", tags=["gestures"])
    def set_mapping(gesture: str, body: ActionsBody, request: Request) -> list[dict]:
        """Replace the actions of one gesture (in memory, until the server restarts)."""
        actions: ActionMap = request.app.state.actions
        actions.set(gesture, body.actions)  # UnknownGesture -> 404
        return actions.to_dict()[gesture]

    @app.post("/predict", response_model=PredictResponse, tags=["predict"])
    def predict(body: PredictRequest, request: Request) -> PredictResponse:
        """Classify one hand. With ``execute: true`` the mapped actions go to the board."""
        st = request.app.state
        _need_predictor(request.app)
        if body.execute and not st.board.connected:
            # fail before doing any work, the caller asked for something we can't do
            # (kiểm tra board trước khi chạy model cho đỡ tốn thời gian)
            raise BoardUnavailable("board is not connected")
        pred, ms = _classify(request.app, body)
        if pred is None:
            raise HTTPException(422, "degenerate landmarks (wrist and middle knuckle coincide)")
        accepted = pred.confidence >= st.min_confidence
        executed = _run_gesture(request.app, pred.label) if body.execute and accepted else []
        return _response(pred, ms, accepted, executed)

    @app.get("/board", response_model=BoardInfo, tags=["board"])
    def board_info(request: Request) -> BoardInfo:
        return BoardInfo(**request.app.state.board.info())

    @app.post("/board/connect", response_model=BoardInfo, tags=["board"])
    def board_connect(body: BoardConnectRequest, request: Request) -> BoardInfo:
        board: BoardManager = request.app.state.board
        board.connect(MOCK_PORT if body.mock else body.port)
        return BoardInfo(**board.info())

    @app.post("/board/disconnect", response_model=BoardInfo, tags=["board"])
    def board_disconnect(request: Request) -> BoardInfo:
        request.app.state.board.disconnect()
        return BoardInfo(**request.app.state.board.info())

    @app.get("/board/status", response_model=BoardStatusOut, tags=["board"])
    def board_status(request: Request) -> BoardStatusOut:
        s = request.app.state.board.status()
        return BoardStatusOut(servo=s.servo, led=s.led, uptime_ms=s.uptime_ms)

    @app.post("/board/command", response_model=ActionResultOut, tags=["board"])
    def board_command(action: Action, request: Request) -> ActionResultOut:
        """Send one raw action (servo / led / lcd) without any gesture involved."""
        (result,) = request.app.state.board.execute([action])
        return ActionResultOut(action=result.action, reply=result.reply)

    @app.websocket("/ws/predict")
    async def ws_predict(
        ws: WebSocket,
        execute: bool = Query(False, description="drive the board on every new stable gesture"),
        window: int = Query(3, ge=1, le=30, description="frames in a row to confirm a gesture"),
    ) -> None:
        """Stream landmark frames in, get a prediction per frame back.

        Client sends ``{"landmarks": [...], "handedness": "Right"}`` per frame. Server answers
        ``{"type": "prediction", ..., "stable": bool, "executed": [...]}``, ``{"type": "no_hand"}``
        for unusable landmarks, or ``{"type": "error", "detail": ...}`` for a bad message.
        ``stable`` is true only on the frame where a gesture is confirmed; that is also when the
        board gets commanded (if ``execute``), so a held pose fires once.
        """
        st = ws.app.state
        await ws.accept()
        if st.predictor is None:
            await ws.close(code=1013, reason="no model loaded")  # 1013 = try again later
            return
        # one per connection, state is not shared (mỗi kết nối có stabilizer riêng)
        stabilizer = Stabilizer(window)
        try:
            while True:
                text = await ws.receive_text()
                try:
                    data = json.loads(text)
                except ValueError:
                    await ws.send_json({"type": "error", "detail": "message is not valid JSON"})
                    continue
                try:
                    frame = LandmarksIn.model_validate(data)
                except ValidationError as exc:
                    # drop ctx/input from the error list, they are not always JSON serializable
                    detail = exc.errors(include_url=False, include_context=False,
                                        include_input=False)
                    await ws.send_json({"type": "error", "detail": detail})
                    continue
                # torch + serial are blocking, keep them off the event loop
                # (chạy trong thread riêng để không đứng cả server)
                pred, ms = await run_in_threadpool(_classify, ws.app, frame)
                if pred is None:
                    stabilizer.update(None)
                    await ws.send_json({"type": "no_hand"})
                    continue
                accepted = pred.confidence >= st.min_confidence
                fired = stabilizer.update(pred.label if accepted else None)
                executed: list[ActionResultOut] = []
                error = None
                if fired and execute:
                    try:
                        executed = await run_in_threadpool(_run_gesture, ws.app, fired)
                    except (BoardUnavailable, BoardError, BoardTimeout, ProtocolError) as exc:
                        # keep streaming, the board may come back; tell the client instead
                        error = str(exc)
                out = _response(pred, ms, accepted, executed).model_dump()
                out.update(type="prediction", stable=fired is not None, board_error=error)
                await ws.send_json(out)
        except WebSocketDisconnect:
            pass
