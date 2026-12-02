// Types mirroring the FastAPI schemas in src/gesturelink/api/schemas.py and actions.py.

export type Handedness = "Left" | "Right";

export interface ServoAction {
  type: "servo";
  degrees: number; // 0-180
}

export interface LedAction {
  type: "led";
  // "on" / "off" or a 4-bit mask 0-15; the server always answers with the int mask
  value: number | "on" | "off";
}

export interface LcdAction {
  type: "lcd";
  row: number; // 0-1
  text: string; // printable ASCII, max 64 chars, "{label}" = gesture name
}

export type Action = ServoAction | LedAction | LcdAction;
export type ActionType = Action["type"];

export interface BoardInfo {
  connected: boolean;
  mock: boolean;
  port: string | null;
}

export interface BoardStatus {
  servo: number;
  led: number;
  uptime_ms: number;
}

export interface Health {
  status: "ok";
  version: string;
  model_loaded: boolean;
  num_labels: number;
  val_accuracy: number | null;
  min_confidence: number;
  board: BoardInfo;
}

export interface Gesture {
  id: number;
  name: string;
  description: string;
  actions: Action[];
}

/** gesture name -> actions, as returned by GET /mapping */
export type Mapping = Record<string, Action[]>;

/** Either 21 [x, y, z] triples or a flat list of 63 numbers. */
export type Landmarks = number[][] | number[];

export interface PredictRequest {
  landmarks: Landmarks;
  handedness?: Handedness | null;
  execute?: boolean;
}

export interface ActionResult {
  action: Action;
  reply: string;
}

export interface PredictResponse {
  label: string;
  label_id: number;
  confidence: number;
  probabilities: Record<string, number>;
  accepted: boolean; // false when confidence < server min_confidence
  latency_ms: number;
  executed: ActionResult[];
}

export interface BoardConnectRequest {
  port?: string | null;
  mock?: boolean;
}
