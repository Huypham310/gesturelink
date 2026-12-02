import { afterEach, describe, expect, it, vi } from "vitest";
import {
  API_URL,
  ApiError,
  connectBoard,
  disconnectBoard,
  formatDetail,
  getBoard,
  getBoardStatus,
  getGestures,
  getHealth,
  getLabels,
  getMapping,
  predict,
  putMapping,
  sendBoardCommand,
} from "./client";

function mockFetch(status: number, body: unknown) {
  const fn = vi.fn().mockResolvedValue(
    new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } }),
  );
  vi.stubGlobal("fetch", fn);
  return fn;
}

afterEach(() => vi.unstubAllGlobals());

describe("formatDetail", () => {
  it("passes strings through", () => {
    expect(formatDetail("board is not connected")).toBe("board is not connected");
  });

  it("joins validation errors with their location", () => {
    const detail = [{ type: "value_error", loc: ["body", "landmarks"], msg: "expected 21x3" }];
    expect(formatDetail(detail)).toBe("landmarks: expected 21x3");
  });

  it("falls back for unknown shapes", () => {
    expect(formatDetail(undefined, "boom")).toBe("boom");
    expect(formatDetail({ msg: "object, not list" }, "boom")).toBe("boom");
    expect(formatDetail(42)).toBe("request failed"); // default fallback text
  });

  it("falls back for an empty error list", () => {
    expect(formatDetail([], "nothing to show")).toBe("nothing to show");
  });

  it("joins several errors with a semicolon and drops the body prefix", () => {
    const detail = [
      { loc: ["body", "landmarks"], msg: "expected 21x3" },
      { loc: ["body", "handedness"], msg: "bad value" },
    ];
    expect(formatDetail(detail)).toBe("landmarks: expected 21x3; handedness: bad value");
  });

  it("keeps nested locations and tolerates a missing loc", () => {
    expect(formatDetail([{ loc: ["body", "actions", 0, "degrees"], msg: "too big" }])).toBe(
      "actions.0.degrees: too big",
    );
    expect(formatDetail([{ msg: "no location" }])).toBe("no location");
  });

  it("stringifies entries that have no msg", () => {
    expect(formatDetail(["plain text error", 7])).toBe("plain text error; 7");
  });
});

describe("endpoint wrappers", () => {
  // [call, expected path, expected method, expected json body]
  const cases: [string, () => Promise<unknown>, string, string, unknown?][] = [
    ["getLabels", () => getLabels(), "/labels", "GET"],
    ["getGestures", () => getGestures(), "/gestures", "GET"],
    ["getMapping", () => getMapping(), "/mapping", "GET"],
    ["getBoard", () => getBoard(), "/board", "GET"],
    ["getBoardStatus", () => getBoardStatus(), "/board/status", "GET"],
    ["connectBoard", () => connectBoard({ mock: true }), "/board/connect", "POST", { mock: true }],
    ["connectBoard (port)", () => connectBoard({ port: "COM3" }), "/board/connect", "POST", { port: "COM3" }],
    ["disconnectBoard", () => disconnectBoard(), "/board/disconnect", "POST"],
    [
      "sendBoardCommand",
      () => sendBoardCommand({ type: "lcd", row: 1, text: "hi" }),
      "/board/command",
      "POST",
      { type: "lcd", row: 1, text: "hi" },
    ],
  ];

  it.each(cases)("%s hits the right route", async (_name, call, path, method, body) => {
    const fetchMock = mockFetch(200, {});
    await call();
    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe(`${API_URL}${path}`);
    // GET calls leave the method unset (fetch default)
    expect(init.method ?? "GET").toBe(method);
    if (body === undefined) {
      expect(init.body).toBeUndefined();
      expect(init.headers["Content-Type"]).toBeUndefined(); // no body -> no content type
    } else {
      expect(JSON.parse(init.body)).toEqual(body);
    }
  });

  it("returns the parsed JSON body", async () => {
    mockFetch(200, ["open_palm", "fist"]);
    await expect(getLabels()).resolves.toEqual(["open_palm", "fist"]);
  });

  it("forwards the AbortSignal of getHealth to fetch", async () => {
    const fetchMock = mockFetch(200, { status: "ok" });
    const ctrl = new AbortController();
    await getHealth(ctrl.signal);
    expect(fetchMock.mock.calls[0][1].signal).toBe(ctrl.signal);
  });

  it("uses the /api prefix by default", () => {
    expect(API_URL).toBe("/api");
  });
});

describe("error handling", () => {
  it("formats FastAPI 422 validation errors from a real response body", async () => {
    mockFetch(422, { detail: [{ type: "x", loc: ["body", "landmarks"], msg: "expected 63 values" }] });
    await expect(predict({ landmarks: [] })).rejects.toMatchObject({
      status: 422,
      message: "landmarks: expected 63 values",
    });
  });

  it.each([
    [404, "unknown gesture 'wave'"],
    [502, "board replied ERR out_of_range"],
    [504, "no reply from the board"],
  ])("keeps the detail of a %i response", async (status, detail) => {
    mockFetch(status, { detail });
    const err = await sendBoardCommand({ type: "servo", degrees: 1 }).catch((e) => e);
    expect(err).toBeInstanceOf(ApiError);
    expect(err.status).toBe(status);
    expect(err.message).toBe(detail);
  });

  it("falls back to status text when the JSON error has no detail", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(new Response("{}", { status: 500, statusText: "Server Error" })),
    );
    await expect(getMapping()).rejects.toThrow("500 Server Error");
  });

  it("explains an unreachable server even for non-Error rejections", async () => {
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue("offline"));
    await expect(getBoard()).rejects.toThrow("network error");
  });

  it("ApiError carries its name and status", () => {
    const e = new ApiError(418, "teapot");
    expect(e).toBeInstanceOf(Error);
    expect([e.name, e.status, e.message]).toEqual(["ApiError", 418, "teapot"]);
  });
});

describe("client", () => {
  it("GETs /health under the api prefix", async () => {
    const fetchMock = mockFetch(200, { status: "ok" });
    await getHealth();
    expect(fetchMock.mock.calls[0][0]).toBe("/api/health");
  });

  it("POSTs predict as JSON", async () => {
    const fetchMock = mockFetch(200, { label: "fist" });
    await predict({ landmarks: [1, 2], handedness: "Left", execute: true });
    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe("/api/predict");
    expect(init.method).toBe("POST");
    expect(init.headers["Content-Type"]).toBe("application/json");
    expect(JSON.parse(init.body)).toEqual({ landmarks: [1, 2], handedness: "Left", execute: true });
  });

  it("wraps actions and encodes the gesture in PUT /mapping", async () => {
    const fetchMock = mockFetch(200, []);
    await putMapping("open palm", [{ type: "servo", degrees: 10 }]);
    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe("/api/mapping/open%20palm");
    expect(init.method).toBe("PUT");
    expect(JSON.parse(init.body)).toEqual({ actions: [{ type: "servo", degrees: 10 }] });
  });

  it("turns an HTTP error into ApiError with the server detail", async () => {
    mockFetch(409, { detail: "board is not connected" });
    await expect(predict({ landmarks: [] })).rejects.toMatchObject({
      name: "ApiError",
      status: 409,
      message: "board is not connected",
    });
  });

  it("handles a non-JSON error body", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response("bad gateway", { status: 502, statusText: "Bad Gateway" })));
    await expect(getHealth()).rejects.toThrow("502 Bad Gateway");
  });

  it("reports status 0 when the server is unreachable", async () => {
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new TypeError("Failed to fetch")));
    const err = await getHealth().catch((e) => e);
    expect(err).toBeInstanceOf(ApiError);
    expect(err.status).toBe(0);
    expect(err.message).toContain("cannot reach the API");
  });
});
