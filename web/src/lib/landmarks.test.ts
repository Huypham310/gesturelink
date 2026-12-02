import { describe, expect, it } from "vitest";
import { FEATURE_DIM, SAMPLES, formatLandmarks, parseLandmarks } from "./landmarks";

const points = (n = 21) => Array.from({ length: n }, (_, i) => [i / 100, i / 50, 0]);

describe("parseLandmarks", () => {
  it("accepts 21x3", () => {
    const r = parseLandmarks(JSON.stringify(points()));
    expect(r.landmarks).toHaveLength(21);
    expect(r.handedness).toBeUndefined();
  });

  it("accepts a flat list of 63", () => {
    const r = parseLandmarks(JSON.stringify(points().flat()));
    expect(r.landmarks).toHaveLength(FEATURE_DIM);
  });

  it("accepts an object body with handedness", () => {
    const r = parseLandmarks(JSON.stringify({ landmarks: points(), handedness: "Left" }));
    expect(r.handedness).toBe("Left");
  });

  it.each([
    ["garbage", "not valid JSON"],
    ["{}", "expected a list"],
    [JSON.stringify(points(20)), "got 20 items"],
    [JSON.stringify(Array.from({ length: 62 }, () => 0)), "got 62 items"],
    [JSON.stringify([...points(20), [1, 2]]), "3 finite numbers"],
    [JSON.stringify([...points(20), [1, 2, "x"]]), "3 finite numbers"],
  ])("rejects %s", (text, message) => {
    expect(() => parseLandmarks(text)).toThrow(message);
  });
});

describe("samples", () => {
  it("has one valid sample per gesture and round-trips through the formatter", () => {
    expect(SAMPLES.map((s) => s.label)).toContain("fist");
    for (const s of SAMPLES) {
      expect(s.landmarks).toHaveLength(21);
      expect(parseLandmarks(formatLandmarks(s.landmarks)).landmarks).toEqual(s.landmarks);
    }
  });
});
