import { useEffect, useState } from "react";
import { getGestures, getMapping, putMapping } from "../api/client";
import type { Action, Mapping } from "../api/types";
import { defaultAction, validateAction } from "../lib/actions";
import { ActionRow } from "./ActionRow";

/** Edit which board actions run for each gesture. Saved with PUT /mapping/{gesture} (server memory). */
export function MappingEditor() {
  const [saved, setSaved] = useState<Mapping>({});
  const [draft, setDraft] = useState<Mapping>({});
  const [descriptions, setDescriptions] = useState<Record<string, string>>({});
  const [selected, setSelected] = useState("");
  const [loadError, setLoadError] = useState<string | null>(null);
  const [message, setMessage] = useState<{ kind: "ok" | "error"; text: string } | null>(null);
  const [busy, setBusy] = useState(false);
  // TODO: gom chung state cho led input để khỏi cần remount
  // bump to remount the rows (the led input is uncontrolled) after a discard
  const [version, setVersion] = useState(0);

  useEffect(() => {
    let alive = true;
    Promise.all([getMapping(), getGestures()])
      .then(([mapping, gestures]) => {
        if (!alive) return;
        setSaved(mapping);
        setDraft(structuredClone(mapping));
        setDescriptions(Object.fromEntries(gestures.map((g) => [g.name, g.description])));
        // keep gesture order from the server (id order), not alphabetical
        setSelected(gestures[0]?.name ?? Object.keys(mapping)[0] ?? "");
      })
      .catch((e) => alive && setLoadError(e instanceof Error ? e.message : "failed to load mapping"));
    return () => {
      alive = false;
    };
  }, []);

  const names = Object.keys(draft);
  const actions: Action[] = draft[selected] ?? [];
  const dirty = JSON.stringify(draft[selected]) !== JSON.stringify(saved[selected]);
  const errors = actions.map(validateAction);
  const hasErrors = errors.some(Boolean);

  function setActions(next: Action[]) {
    setDraft((d) => ({ ...d, [selected]: next }));
    setMessage(null);
  }

  async function save() {
    setBusy(true);
    setMessage(null);
    try {
      const stored = await putMapping(selected, actions);
      // use what the server stored, it normalizes e.g. led "on" -> 15
      setSaved((s) => ({ ...s, [selected]: stored }));
      setDraft((d) => ({ ...d, [selected]: structuredClone(stored) }));
      setVersion((v) => v + 1);
      setMessage({ kind: "ok", text: `saved ${selected}` });
    } catch (e) {
      setMessage({ kind: "error", text: e instanceof Error ? e.message : "save failed" });
    } finally {
      setBusy(false);
    }
  }

  function discard() {
    setDraft((d) => ({ ...d, [selected]: structuredClone(saved[selected] ?? []) }));
    setVersion((v) => v + 1);
    setMessage(null);
  }

  return (
    <section className="card" aria-labelledby="map-h">
      <h2 id="map-h">Gesture mapping</h2>
      {loadError && (
        <p className="error" role="alert">
          {loadError}
        </p>
      )}
      {!loadError && names.length === 0 && <p className="muted">loading...</p>}

      {names.length > 0 && (
        <>
          <div className="row">
            <label>
              Gesture{" "}
              <select value={selected} onChange={(e) => { setSelected(e.target.value); setMessage(null); }}>
                {names.map((n) => (
                  <option key={n}>{n}</option>
                ))}
              </select>
            </label>
            <span className="muted">{descriptions[selected]}</span>
          </div>

          {actions.length === 0 && <p className="muted">no actions, this gesture does nothing</p>}
          {actions.map((a, i) => (
            <ActionRow
              key={`${version}-${i}`}
              action={a}
              error={errors[i]}
              onChange={(next) => setActions(actions.map((x, j) => (j === i ? next : x)))}
              onRemove={() => setActions(actions.filter((_, j) => j !== i))}
            />
          ))}

          <div className="row">
            <button type="button" onClick={() => setActions([...actions, defaultAction("servo")])}>
              + add action
            </button>
            <button type="button" onClick={discard} disabled={!dirty || busy}>
              Discard
            </button>
            <button type="button" className="primary" onClick={save} disabled={!dirty || hasErrors || busy}>
              {busy ? "Saving..." : "Save"}
            </button>
            {message && (
              <span className={message.kind === "ok" ? "ok" : "error"} role={message.kind === "ok" ? "status" : "alert"}>
                {message.text}
              </span>
            )}
          </div>
          <p className="muted small">Changes live in server memory until it restarts; edit configs/actions.json to keep them.</p>
        </>
      )}
    </section>
  );
}
