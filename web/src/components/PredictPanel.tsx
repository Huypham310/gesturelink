import { useState } from "react";
import { predict } from "../api/client";
import type { Handedness, PredictResponse } from "../api/types";
import { describeAction } from "../lib/actions";
import { LandmarkParseError, SAMPLES, formatLandmarks, parseLandmarks } from "../lib/landmarks";

type HandChoice = "auto" | Handedness;

/** Paste landmarks (21x3 or flat 63) or load a fixture sample, POST /predict, show the result. */
export function PredictPanel() {
  const [text, setText] = useState("");
  const [sampleLabel, setSampleLabel] = useState(SAMPLES[0]?.label ?? "");
  const [hand, setHand] = useState<HandChoice>("auto");
  const [execute, setExecute] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<PredictResponse | null>(null);

  function loadSample() {
    const s = SAMPLES.find((x) => x.label === sampleLabel);
    if (!s) return;
    setText(formatLandmarks(s.landmarks));
    setHand(s.handedness);
    setError(null);
  }

  async function run() {
    setError(null);
    let parsed;
    try {
      parsed = parseLandmarks(text);
    } catch (e) {
      // input sai thì không gửi lên server
    // bad input never reaches the server
      setError(e instanceof LandmarkParseError ? e.message : "could not read the input");
      return;
    }
    // explicit dropdown wins; otherwise use what the pasted object said (if anything)
    const handedness = hand === "auto" ? (parsed.handedness ?? null) : hand;
    setBusy(true);
    try {
      setResult(await predict({ landmarks: parsed.landmarks, handedness, execute }));
    } catch (e) {
      setResult(null);
      setError(e instanceof Error ? e.message : "request failed");
    } finally {
      setBusy(false);
    }
  }

  return (
    <section className="card" aria-labelledby="predict-h">
      <h2 id="predict-h">Predict</h2>
      <p className="muted">
        Paste 21&times;3 landmarks or a flat list of 63 numbers (raw MediaPipe values), or load a sample.
      </p>

      <div className="row">
        <label>
          Sample{" "}
          <select value={sampleLabel} onChange={(e) => setSampleLabel(e.target.value)}>
            {SAMPLES.map((s) => (
              <option key={s.label}>{s.label}</option>
            ))}
          </select>
        </label>
        <button type="button" onClick={loadSample}>
          Load sample
        </button>
      </div>

      <textarea
        aria-label="landmarks JSON"
        rows={8}
        spellCheck={false}
        value={text}
        placeholder="[[0.52, 0.59, 0.0], ... 21 points ...]"
        onChange={(e) => setText(e.target.value)}
      />

      <div className="row">
        <label>
          Hand{" "}
          <select value={hand} onChange={(e) => setHand(e.target.value as HandChoice)}>
            <option value="auto">auto</option>
            <option value="Left">Left</option>
            <option value="Right">Right</option>
          </select>
        </label>
        <label>
          <input type="checkbox" checked={execute} onChange={(e) => setExecute(e.target.checked)} /> send to
          board
        </label>
        <button type="button" className="primary" onClick={run} disabled={busy || !text.trim()}>
          {busy ? "Predicting..." : "Predict"}
        </button>
      </div>

      {error && (
        <p className="error" role="alert">
          {error}
        </p>
      )}
      {result && <PredictResult r={result} />}
    </section>
  );
}

function PredictResult({ r }: { r: PredictResponse }) {
  // highest probability first
  const probs = Object.entries(r.probabilities).sort((a, b) => b[1] - a[1]);
  return (
    <div className="result" aria-label="prediction result">
      <div className="result-head">
        <span className="big" data-testid="label">
          {r.label}
        </span>
        <span>{(r.confidence * 100).toFixed(1)}%</span>
        <span className={`badge ${r.accepted ? "badge-ok" : "badge-warn"}`}>
          {r.accepted ? "accepted" : "below min confidence"}
        </span>
        <span className="muted">{r.latency_ms.toFixed(2)} ms</span>
      </div>

      <ul className="bars">
        {probs.map(([name, p]) => (
          <li key={name}>
            <span className="bar-name">{name}</span>
            <span className="bar">
              <span className="bar-fill" style={{ width: `${(p * 100).toFixed(1)}%` }} />
            </span>
            <span className="bar-val">{(p * 100).toFixed(1)}%</span>
          </li>
        ))}
      </ul>

      <h3>Executed</h3>
      {r.executed.length ? (
        <ul className="executed">
          {r.executed.map((e, i) => (
            <li key={i}>
              <code>{describeAction(e.action)}</code> &rarr; <code>{e.reply}</code>
            </li>
          ))}
        </ul>
      ) : (
        <p className="muted">nothing sent to the board</p>
      )}
    </div>
  );
}
