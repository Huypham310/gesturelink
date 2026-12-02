// Thin fetch wrapper around the GestureLink backend. Every call goes through request()
// so errors are normalized into ApiError (HTTP status + readable message).
import type {
  Action,
  ActionResult,
  BoardConnectRequest,
  BoardInfo,
  BoardStatus,
  Gesture,
  Health,
  Mapping,
  PredictRequest,
  PredictResponse,
} from "./types";

// mặc định "/api" để đi qua proxy của vite
// "/api" is proxied to :8000 by vite; override with VITE_API_URL to call the backend directly
export const API_URL: string = (import.meta.env?.VITE_API_URL as string | undefined) ?? "/api";

export class ApiError extends Error {
  /** HTTP status, or 0 when the server could not be reached at all. */
  readonly status: number;

  constructor(status: number, message: string) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

/**
 * Turn FastAPI's `detail` into one line. It is a string for HTTPException and a list of
 * {loc, msg} for 422 validation errors (see validation_handler in api/app.py).
 */
export function formatDetail(detail: unknown, fallback = "request failed"): string {
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail)) {
    const parts = detail.map((e) => {
      if (e && typeof e === "object" && "msg" in e) {
        const loc = Array.isArray((e as { loc?: unknown[] }).loc)
          ? ((e as { loc: unknown[] }).loc.filter((p) => p !== "body").join("."))
          : "";
        return loc ? `${loc}: ${String((e as { msg: unknown }).msg)}` : String((e as { msg: unknown }).msg);
      }
      return String(e);
    });
    if (parts.length) return parts.join("; ");
  }
  return fallback;
}

async function request<T>(path: string, init: RequestInit & { json?: unknown } = {}): Promise<T> {
  const { json, headers, ...rest } = init;
  let res: Response;
  try {
    res = await fetch(`${API_URL}${path}`, {
      ...rest,
      headers: { ...(json !== undefined ? { "Content-Type": "application/json" } : {}), ...headers },
      body: json !== undefined ? JSON.stringify(json) : rest.body,
    });
  } catch (err) {
    // network down / backend not started (chưa chạy gesturelink serve)
    throw new ApiError(0, `cannot reach the API (${err instanceof Error ? err.message : "network error"})`);
  }

  if (!res.ok) {
    let detail: unknown;
    try {
      detail = (await res.json())?.detail;
    } catch {
      // body was not JSON (e.g. the vite proxy answering 502/504 with plain text)
    }
    throw new ApiError(res.status, formatDetail(detail, `${res.status} ${res.statusText}`.trim()));
  }
  return (await res.json()) as T;
}

export const getHealth = (signal?: AbortSignal) => request<Health>("/health", { signal });

export const getLabels = () => request<string[]>("/labels");
export const getGestures = () => request<Gesture[]>("/gestures");
export const getMapping = () => request<Mapping>("/mapping");

export const putMapping = (gesture: string, actions: Action[]) =>
  request<Action[]>(`/mapping/${encodeURIComponent(gesture)}`, { method: "PUT", json: { actions } });

export const predict = (body: PredictRequest) =>
  request<PredictResponse>("/predict", { method: "POST", json: body });

export const getBoard = () => request<BoardInfo>("/board");
export const getBoardStatus = () => request<BoardStatus>("/board/status");
export const connectBoard = (body: BoardConnectRequest) =>
  request<BoardInfo>("/board/connect", { method: "POST", json: body });
export const disconnectBoard = () => request<BoardInfo>("/board/disconnect", { method: "POST" });
export const sendBoardCommand = (action: Action) =>
  request<ActionResult>("/board/command", { method: "POST", json: action });
