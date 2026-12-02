import { describe, expect, it } from "vitest";
import { defaultAction, describeAction, parseLedInput, validateAction, validateActions } from "./actions";

describe("parseLedInput", () => {
  it("keeps on/off words and parses digits", () => {
    expect(parseLedInput(" ON ")).toBe("on");
    expect(parseLedInput("off")).toBe("off");
    expect(parseLedInput("5")).toBe(5);
  });

  it("returns NaN for junk so validation fails", () => {
    expect(parseLedInput("abc")).toBeNaN();
    expect(parseLedInput("-1")).toBeNaN();
  });
});

describe("validateAction", () => {
  it("accepts the defaults", () => {
    for (const t of ["servo", "led", "lcd"] as const) {
      expect(validateAction(defaultAction(t))).toBeNull();
    }
  });

  it("checks ranges", () => {
    expect(validateAction({ type: "servo", degrees: 181 })).toMatch(/servo/);
    expect(validateAction({ type: "servo", degrees: 1.5 })).toMatch(/whole number/);
    expect(validateAction({ type: "led", value: 16 })).toMatch(/led/);
    expect(validateAction({ type: "led", value: NaN })).toMatch(/led/);
    expect(validateAction({ type: "lcd", row: 2, text: "x" })).toMatch(/row/);
    expect(validateAction({ type: "lcd", row: 0, text: "caf\u00e9" })).toMatch(/ASCII/);
    expect(validateAction({ type: "lcd", row: 0, text: "x".repeat(65) })).toMatch(/longer/);
  });

  it("names the first bad action in a list", () => {
    const list = [defaultAction("servo"), { type: "servo", degrees: 999 } as const];
    expect(validateActions(list)).toMatch(/^action 2:/);
    expect(validateActions([defaultAction("led")])).toBeNull();
  });
});

describe("describeAction", () => {
  it("prints a short line", () => {
    expect(describeAction({ type: "servo", degrees: 90 })).toBe("servo 90°");
    expect(describeAction({ type: "lcd", row: 1, text: "hi" })).toBe('lcd[1] "hi"');
  });
});
