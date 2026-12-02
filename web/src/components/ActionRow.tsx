import type { Action, ActionType } from "../api/types";
import { ACTION_TYPES, LCD_TEXT_MAX, LED_MAX, SERVO_MAX, defaultAction, parseLedInput } from "../lib/actions";

interface Props {
  action: Action;
  onChange: (next: Action) => void;
  onRemove?: () => void;
  /** error from validateAction, shown under the row */
  error?: string | null;
}

/** One editable action: a type dropdown plus the fields that type needs (servo / led / lcd). */
export function ActionRow({ action, onChange, onRemove, error }: Props) {
  function changeType(type: ActionType) {
    // switching type resets the fields, they don't carry over
    if (type !== action.type) onChange(defaultAction(type));
  }

  return (
    <div className="action-row">
      <select aria-label="action type" value={action.type} onChange={(e) => changeType(e.target.value as ActionType)}>
        {ACTION_TYPES.map((t) => (
          <option key={t}>{t}</option>
        ))}
      </select>

      {action.type === "servo" && (
        <label>
          degrees{" "}
          <input
            type="number"
            min={0}
            max={SERVO_MAX}
            value={Number.isNaN(action.degrees) ? "" : action.degrees}
            onChange={(e) => onChange({ ...action, degrees: e.target.value === "" ? NaN : Number(e.target.value) })}
          />
        </label>
      )}

      {action.type === "led" && (
        <label>
          value{" "}
          {/* text on purpose: accepts on / off / 0-15 */}
          <input
            type="text"
            size={5}
            title={`on, off or a mask 0-${LED_MAX}`}
            defaultValue={String(action.value)}
            key={action.type}
            onChange={(e) => onChange({ ...action, value: parseLedInput(e.target.value) })}
          />
        </label>
      )}

      {action.type === "lcd" && (
        <>
          <label>
            row{" "}
            <select value={action.row} onChange={(e) => onChange({ ...action, row: Number(e.target.value) })}>
              <option value={0}>0</option>
              <option value={1}>1</option>
            </select>
          </label>
          <label>
            text{" "}
            <input
              type="text"
              maxLength={LCD_TEXT_MAX}
              value={action.text}
              onChange={(e) => onChange({ ...action, text: e.target.value })}
            />
          </label>
        </>
      )}

      {onRemove && (
        <button type="button" className="link" onClick={onRemove} aria-label="remove action">
          remove
        </button>
      )}
      {error && (
        <span className="error inline" role="alert">
          {error}
        </span>
      )}
    </div>
  );
}
