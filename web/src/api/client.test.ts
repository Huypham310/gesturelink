import { afterEach, describe, expect, it, vi } from "vitest";
import { ApiError, formatDetail, getHealth, predict, putMapping } from "./client";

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
