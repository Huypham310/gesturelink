# GestureLink

Control an Arduino with hand gestures from a webcam.

MediaPipe finds the 21 hand landmarks in each frame, a small PyTorch classifier trained on a
self-collected landmark dataset turns them into a gesture, and a debounced command pipeline sends
the matching action (servo angle, LEDs, LCD text) to an Arduino Uno over a tiny serial protocol.
A FastAPI + React dashboard shows the live view, lets you remap gestures to actions, and reports
end-to-end latency.

> Status: early work in progress.

## Planned pieces

- `src/gesturelink/`: capture, landmark extraction, dataset tools, classifier, FastAPI backend
- `firmware/`: PlatformIO project for the Arduino Uno (servo, LEDs, 16x2 LCD)
- `web/`: React + TypeScript dashboard

Everything runs locally: no cloud APIs, the model is small enough for CPU inference.

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
pip install -e ".[dev]"
gesturelink info          # versions + cameras that open
```

Firmware (needs [PlatformIO](https://platformio.org/), details in [Firmware](#firmware)):

```bash
cd firmware
pio run -t upload         # Arduino Uno on the first USB serial port
```

## Data

Gestures (`configs/labels.json`): `open_palm`, `fist`, `thumbs_up`, `peace`, `point`, `ok`, `none`.

Each sample is one hand: 21 MediaPipe landmarks x (x, y, z) = 63 floats. Raw detections are stored
as CSV (`label,label_id,session_id,timestamp_ms,handedness,x0,y0,z0,...,z20`); `prepare` normalizes
them (subtract the wrist, divide by the wrist -> middle-knuckle distance) so position and distance
from the camera don't matter. Landmarks come from the MediaPipe **Tasks** `HandLandmarker`
(the old `mp.solutions` API is not in mediapipe 1.x).

```bash
gesturelink download-model                         # free hand_landmarker.task -> models/
gesturelink collect --label fist --samples 200     # webcam, one CSV per session in data/raw/
gesturelink collect --label ok --images photos/ok  # same, but from a folder of images
gesturelink prepare                                # data/raw -> data/processed/{dataset.npz,meta.json}
gesturelink synthesize --out data/raw/syn.csv      # fake landmarks, no camera needed
```

`prepare` does a stratified 80/20 train/val split (seed 42) and writes `dataset.npz`
(`X_train`, `y_train`, `X_val`, `y_val`) plus `meta.json` (labels, per-class counts, sources).
Options: `--val-fraction`, `--seed`, `--mirror-left`.

Real recordings live in `data/` and are gitignored. `tests/fixtures/landmarks/samples.csv` holds
140 synthetic samples (20 per gesture) so tests and CI run without a camera. See
`models/README.md` for the model download.

## Model

A small MLP (`63 -> 128 -> 64 -> 7`, 16,903 parameters) on the normalized landmark vector. It
runs on CPU; training on the fixture takes about a second.

```bash
gesturelink prepare                                        # data/raw -> data/processed
gesturelink train                                          # configs/train.json defaults
gesturelink train --epochs 100 --lr 0.0005 --seed 1        # override any config key
gesturelink predict --input data/raw/syn.csv -v            # classify raw CSV rows
```

`train` keeps the epoch with the best val accuracy and writes `models/gesturelink.pt` and
`models/metrics.json` (accuracy, macro F1, per-class report, confusion matrix, loss history).
Training augments with small gaussian noise and random left/right mirroring. From Python:

```python
from gesturelink.model import GesturePredictor

predictor = GesturePredictor("models/gesturelink.pt")
pred = predictor.predict(landmarks)   # raw (21, 3) MediaPipe landmarks
print(pred.label, pred.confidence)    # None if the hand is degenerate
```

Measured on synthetic data: 0.964 val accuracy on the 140-row test fixture (28 val samples),
1.000 on 1,050 synthetic samples. Synthetic hands are easy; real numbers come after collecting
real recordings. Details in `models/README.md`.

## Firmware

The Uno firmware (`firmware/`, PlatformIO + Arduino framework) drives a servo, 4 LEDs and a 16x2
LCD from newline-terminated text commands. It prints `READY gesturelink 0.2` after a reset and
answers every command with one `OK ...` or `ERR <code>` line. Full reference:
[`firmware/PROTOCOL.md`](firmware/PROTOCOL.md).

| Command | Reply |
|---|---|
| `PING` | `OK PONG gesturelink 0.2` |
| `SERVO <0-180>` | `OK SERVO <deg>` |
| `LED <mask 0-15 \| on \| off>` | `OK LED <mask>` |
| `LCD <row 0-1> <text up to 16 chars>` | `OK LCD <row>` |
| `STATUS` | `OK STATUS servo=<deg> led=<mask> uptime_ms=<ms>` |

Wiring (pins can be changed with `-DPIN_xxx` build flags, see `firmware/src/config.h`):

| Part | Uno pins |
|---|---|
| Servo signal | D9 (5 V and GND from the board; use an external supply for bigger servos) |
| LEDs 0-3 | D2, D3, D8, D10, each through 220 ohm to GND |
| LCD 16x2, 4-bit | RS D12, EN D11, D4-D7 on D7, D6, D5, D4; RW to GND; V0 to a pot or GND |

```bash
cd firmware
pio run                   # build (libraries Servo + LiquidCrystal are downloaded on first run)
pio run -t upload         # flash the board
```

Talk to the board from the PC with the `board` subcommands (the port is auto-detected, or pass
`--port COM3`):

```bash
gesturelink board ping
gesturelink board servo 135
gesturelink board led 0x5          # or: on / off / 0-15
gesturelink board lcd 0 thumbs up
gesturelink board status
```

From Python: `with BoardClient("COM3") as board: board.servo(90)` (`gesturelink.serial_client`).

No board? `firmware/wokwi/` has a [Wokwi](https://wokwi.com/) circuit (`diagram.json`) and a
`wokwi.toml` that loads the `pio run` build. With the Wokwi VS Code extension or `wokwi-cli`
running, its serial port is forwarded to `rfc2217://localhost:4000`:

```bash
gesturelink board --port rfc2217://localhost:4000 ping
```

Tests: `tests/test_serial_protocol.py` covers command encoding, reply parsing, the client (against
a fake serial port) and the CLI; `tests/test_firmware_parser.py` compiles the real firmware parser
(`firmware/src/protocol.cpp`) with `g++` and runs a table of good and bad commands through it
(skipped if there is no compiler). The one test that needs hardware is marked `board` and only runs
when `GESTURELINK_PORT` is set:

```bash
GESTURELINK_PORT=COM3 pytest -m board
```

## Backend

A FastAPI app (`src/gesturelink/api/`) wraps the classifier and the board. It takes **landmarks**
(the 21x3 MediaPipe points), not images, so the browser or any client can run MediaPipe itself and
only send a few hundred bytes per frame. The model and the board are both optional at start-up:
no checkpoint -> prediction endpoints answer 503; no board -> `execute` answers 409.

```bash
gesturelink serve                                   # model only, http://127.0.0.1:8000/docs
gesturelink serve --board mock                      # fake board, see what would be sent
gesturelink serve --board auto                      # detect the Arduino
gesturelink serve --board rfc2217://localhost:4000  # Wokwi simulator
```

Options: `--checkpoint`, `--actions` (gesture -> actions json), `--min-confidence` (default 0.6),
`--host`, `--port`. Or use `uvicorn gesturelink.api.app:app_from_env --factory` with
`GESTURELINK_CHECKPOINT`, `GESTURELINK_PORT`, `GESTURELINK_ACTIONS`, `GESTURELINK_MIN_CONF`.

| Endpoint | What it does |
|---|---|
| `GET /health` | version, model loaded?, val accuracy, board state |
| `GET /labels` | class names in id order |
| `GET /gestures` | id, name, description and mapped actions for every gesture |
| `GET /mapping`, `PUT /mapping/{gesture}` | read / replace the actions of a gesture (in memory) |
| `POST /predict` | classify one hand; `"execute": true` also sends the mapped actions |
| `WS /ws/predict?window=3&execute=false` | stream frames in, predictions out, debounced |
| `GET /board`, `POST /board/connect`, `POST /board/disconnect` | connection (`{"port": "COM3"}`, `{"mock": true}` or `{}` for auto) |
| `GET /board/status` | servo angle, LED mask, uptime from the board |
| `POST /board/command` | one raw action: servo, led or lcd |

```bash
curl -X POST localhost:8000/predict -H "content-type: application/json" \
  -d '{"landmarks": [[0.5,0.9,0.0], ... 21 points ...], "handedness": "Right", "execute": true}'
```

```json
{"label": "fist", "label_id": 1, "confidence": 0.98, "accepted": true, "latency_ms": 0.4,
 "probabilities": {"open_palm": 0.003, "fist": 0.98},
 "executed": [{"action": {"type": "servo", "degrees": 0}, "reply": "OK SERVO 0"}]}
```

- **Landmarks** are either 21 `[x, y, z]` triples or a flat list of 63 numbers, raw MediaPipe
  values (the server normalizes them). Wrong sizes, NaN and bad handedness give 422; a hand whose
  wrist and middle knuckle coincide also gives 422.
- **Actions** (`configs/actions.json`): each gesture maps to a list of `{"type": "servo", "degrees":
  0-180}`, `{"type": "led", "value": "on" | "off" | 0-15}` or `{"type": "lcd", "row": 0-1, "text":
  "..."}`; `{label}` in LCD text becomes the gesture name. `none` maps to nothing.
- **Confidence gate**: below `--min-confidence` the response has `"accepted": false` and the board
  is left alone.
- **WebSocket**: send `{"landmarks": [...], "handedness": "Left"}` per frame, get
  `{"type": "prediction", ..., "stable": true|false, "executed": [...], "board_error": null}`
  back (or `{"type": "no_hand"}` / `{"type": "error", "detail": ...}`). A gesture is `stable`
  after `window` identical accepted frames in a row, and only that frame commands the board, so a
  held pose fires once. A board failure is reported in `board_error` and the stream keeps going.
- **Errors**: board not connected 409, firmware `ERR <code>` 502, no reply 504, unknown gesture 404.
- CORS allows the Vite / CRA dev servers (`localhost:5173`, `localhost:3000`).

The tests (`tests/test_api.py`, `tests/test_api_units.py`) use FastAPI's `TestClient`, a scripted
stub model or a tiny model trained on the fixture, and the built-in `MockBoard` / a fake serial
port, so they run without a webcam or an Arduino.

## Frontend

A small dashboard in `web/` (Vite + React + TypeScript, plain CSS, no UI kit). It talks to the
backend only through `web/src/api/client.ts`, so it works with `--board mock` and no hardware.

```bash
# terminal 1: backend (train a model first, see Model)
gesturelink serve --board mock

# terminal 2: dashboard on http://localhost:5173
cd web
cp .env.example .env      # optional, the defaults already work
npm install
npm run dev
```

The dev server proxies `/api/*` to `http://127.0.0.1:8000` (`VITE_PROXY_TARGET`), so the browser
never makes a cross-origin call; the backend CORS rule for `localhost:5173` is only needed when you
set `VITE_API_URL=http://localhost:8000`.

| Panel | What it does |
|---|---|
| Health strip | polls `GET /health` every 3 s: API version, model loaded + val accuracy, board state |
| Predict | paste 21x3 or flat 63 landmark JSON (or load one of the fixture samples) -> `POST /predict`; shows label, confidence, probability bars, latency, accepted flag and the actions sent to the board (tick "send to board") |
| Board | connect to the mock board, auto-detect or an explicit port; servo / LED readout from `GET /board/status`; send one raw servo / led / lcd command; disconnect |
| Gesture mapping | pick a gesture, edit its list of servo / led / lcd actions, save with `PUT /mapping/{gesture}` (server memory only) |

Input is checked in the browser first (landmark count, servo 0-180, LED `on`/`off`/0-15, LCD row
and ASCII text), the server still validates again and its error message is shown as is.

```bash
npm test          # vitest + Testing Library, fetch is mocked, no backend needed
npm run build     # tsc type check + production bundle in web/dist
```

Live webcam prediction in the browser (getUserMedia + MediaPipe Tasks JS) is not built yet; the
backend already takes landmarks over `WS /ws/predict`, so it is the natural next step.

## Testing

```bash
pip install -e ".[dev]"
pytest                          # 297 passed + 2 skipped, prints the coverage table
cd web && npm test              # 77 vitest tests
cd web && npm run coverage      # same, with the v8 coverage report + thresholds
```

| Suite | Tests | Coverage | Gate |
|---|---|---|---|
| Python (`pytest`, `src/gesturelink`) | 297 passed, 2 skipped | 96.8% (line + branch) | `fail_under = 90` |
| Web (`vitest`, `web/src`) | 77 passed | 92.7% statements, 80.8% branches, 90.2% functions, 94.4% lines | 85 / 75 / 80 / 85 |

Both gates are checked on every run, so a PR that drops coverage fails the test command.
Python coverage is configured in `pyproject.toml` (`[tool.coverage.*]`, `--cov` is part of
pytest's `addopts`); the web thresholds are in `web/vite.config.ts`.

What is covered, and how it runs without hardware:

- **Unit + integration**: landmark normalization, CSV schema, dataset prep, training, the
  predictor, the FastAPI app (`TestClient`), the serial protocol (fake serial port), the CLI.
- **Property-based** (`tests/test_properties.py`, [Hypothesis](https://hypothesis.readthedocs.io/)):
  normalization is invariant to translation and scale and sends the wrist to the origin,
  `Sample` <-> CSV row round trips, the API landmark schema accepts both layouts and rejects any
  wrong length / NaN, and the `Stabilizer` only fires after `window` identical frames and
  once per held pose. 20 properties, 100 random examples each by default.
- **Firmware parser**: the real `protocol.cpp` compiled with `g++` (skipped without a compiler).
- **Mocked hardware**: `info` probes (cv2 / pyserial patched), `collect --images`, the camera
  session with a fake `VideoCapture`, and the MediaPipe wrapper with a fake landmarker.
- **Web**: Testing Library with `fetch` mocked: API client (every route, error mapping),
  `usePolling` (fake timers), `ActionRow`, and the four panels plus `App`.

The 2 skipped tests need real hardware and are skipped automatically:

```bash
GESTURELINK_PORT=COM3 pytest -m board     # Arduino or the Wokwi simulator
GESTURELINK_CAMERA=1 pytest -m camera     # a real webcam
```

No browser end-to-end tests (Playwright) on purpose: the dashboard is covered at component level.

## License

MIT
