// Helpers for editing actions in the UI: defaults, local validation, led input parsing.
// The server validates again, this only gives faster feedback.
import type { Action, ActionType } from "../api/types";

export const SERVO_MAX = 180;
export const LED_MAX = 15;
export const LCD_ROWS = 2;
export const LCD_TEXT_MAX = 64;

export const ACTION_TYPES: ActionType[] = ["servo", "led", "lcd"];

export function defaultAction(type: ActionType): Action {
  switch (type) {
    case "servo":
      return { type: "servo", degrees: 90 };
    case "led":
      return { type: "led", value: "on" };
    case "lcd":
      return { type: "lcd", row: 0, text: "{label}" };
  }
}

// NaN có chủ đích: validateAction sẽ báo lỗi thay vì gửi giá trị sai
/** "on" / "off" stay words, digits become a number, anything else is kept as typed (invalid). */
export function parseLedInput(raw: string): number | "on" | "off" {
  const s = raw.trim().toLowerCase();
  if (s === "on" || s === "off") return s;
  if (/^\d+$/.test(s)) return Number(s);
  return NaN; // validateAction will reject it
}

/** Returns an error message, or null when the action looks fine. */
export function validateAction(a: Action): string | null {
  switch (a.type) {
    case "servo":
      if (!Number.isInteger(a.degrees) || a.degrees < 0 || a.degrees > SERVO_MAX)
        return `servo degrees must be a whole number 0-${SERVO_MAX}`;
      return null;
    case "led":
      if (a.value === "on" || a.value === "off") return null;
      if (!Number.isInteger(a.value) || a.value < 0 || a.value > LED_MAX)
        return `led value must be on, off or 0-${LED_MAX}`;
      return null;
    case "lcd":
      if (a.row !== 0 && a.row !== 1) return "lcd row must be 0 or 1";
      if (a.text.length > LCD_TEXT_MAX) return `lcd text is longer than ${LCD_TEXT_MAX} chars`;
      // eslint-disable-next-line no-control-regex
      if (!/^[\x20-\x7e]*$/.test(a.text)) return "lcd text must be printable ASCII";
      return null;
  }
}

/** First error in a list, prefixed with the action number; null if all are fine. */
export function validateActions(actions: Action[]): string | null {
  for (let i = 0; i < actions.length; i++) {
    const err = validateAction(actions[i]);
    if (err) return `action ${i + 1}: ${err}`;
  }
  return null;
}

/** One-line description, used in the executed list of the predict panel. */
export function describeAction(a: Action): string {
  switch (a.type) {
    case "servo":
      return `servo ${a.degrees}°`;
    case "led":
      return `led ${a.value}`;
    case "lcd":
      return `lcd[${a.row}] "${a.text}"`;
  }
}
