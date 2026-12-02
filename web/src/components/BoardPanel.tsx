import { useCallback, useEffect, useState } from "react";
import {
  connectBoard,
  disconnectBoard,
  getBoard,
  getBoardStatus,
  sendBoardCommand,
} from "../api/client";
import type { Action, ActionResult, BoardInfo, BoardStatus } from "../api/types";
import { defaultAction, describeAction, validateAction } from "../lib/actions";
import { ActionRow } from "./ActionRow";

type Mode = "mock" | "auto" | "port";

/** Connect to the Arduino (mock / auto-detect / explicit port), read its status, send raw commands. */
export function BoardPanel() {
  const [info, setInfo] = useState<BoardInfo | null>(null);
  const [status, setStatus] = useState<BoardStatus | null>(null);
  const [mode, setMode] = useState<Mode>("mock");
  const [port, setPort] = useState("");
  const [command, setCommand] = useState<Action>(defaultAction("servo"));
  const [last, setLast] = useState<ActionResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const refreshStatus = useCallback(async () => {
    try {
      setStatus(await getBoardStatus());
    } catch (e) {
      setStatus(null);
      setError(e instanceof Error ? e.message : "status failed");
    }
  }, []);

  useEffect(() => {
    getBoard()
      .then((b) => {
        setInfo(b);
        if (b.connected) void refreshStatus();
      })
      .catch((e) => setError(e instanceof Error ? e.message : "cannot read board state"));
  }, [refreshStatus]);

  // gói mọi call API: busy + báo lỗi một chỗ
  // wrap an API call: busy flag + error message in one place
  async function run(fn: () => Promise<void>) {
    setBusy(true);
    setError(null);
    try {
      await fn();
    } catch (e) {
      setError(e instanceof Error ? e.message : "request failed");
    } finally {
      setBusy(false);
    }
  }

  const connect = () =>
    run(async () => {
      // auto = no port and not mock -> backend detects the Arduino
      const body = mode === "mock" ? { mock: true } : mode === "port" ? { port: port.trim() } : {};
      const b = await connectBoard(body);
      setInfo(b);
      await refreshStatus();
    });

  const disconnect = () =>
    run(async () => {
      setInfo(await disconnectBoard());
      setStatus(null);
      setLast(null);
    });

  const send = () =>
    run(async () => {
      setLast(await sendBoardCommand(command));
      await refreshStatus(); // show the effect of the command right away
    });

  const connected = info?.connected ?? false;
  const cmdError = validateAction(command);
  const portMissing = mode === "port" && !port.trim();

  return (
    <section className="card" aria-labelledby="board-h">
      <h2 id="board-h">Board</h2>
      <p aria-label="board state">
        {info == null
          ? "unknown"
          : connected
            ? `connected (${info.mock ? "mock" : info.port})`
            : "disconnected"}
      </p>

      <div className="row">
        <label>
          Connect to{" "}
          <select value={mode} onChange={(e) => setMode(e.target.value as Mode)} disabled={connected}>
            <option value="mock">mock board</option>
            <option value="auto">auto-detect</option>
            <option value="port">port...</option>
          </select>
        </label>
        {mode === "port" && (
          <input
            aria-label="serial port"
            placeholder="COM3 or rfc2217://localhost:4000"
            value={port}
            disabled={connected}
            onChange={(e) => setPort(e.target.value)}
          />
        )}
        <button type="button" className="primary" onClick={connect} disabled={busy || connected || portMissing}>
          Connect
        </button>
        <button type="button" onClick={disconnect} disabled={busy || !connected}>
          Disconnect
        </button>
      </div>

      {connected && (
        <>
          <div className="row" aria-label="board readout">
            {status ? (
              <span>
                servo {status.servo}&deg; &middot; led mask {status.led} &middot; uptime{" "}
                {(status.uptime_ms / 1000).toFixed(1)} s
              </span>
            ) : (
              <span className="muted">no status yet</span>
            )}
            <button type="button" onClick={refreshStatus} disabled={busy}>
              Refresh
            </button>
          </div>

          <h3>Raw command</h3>
          <ActionRow action={command} onChange={setCommand} error={cmdError} />
          <div className="row">
            <button type="button" className="primary" onClick={send} disabled={busy || cmdError != null}>
              Send
            </button>
            {last && (
              <span>
                <code>{describeAction(last.action)}</code> &rarr; <code>{last.reply}</code>
              </span>
            )}
          </div>
        </>
      )}

      {error && (
        <p className="error" role="alert">
          {error}
        </p>
      )}
    </section>
  );
}
