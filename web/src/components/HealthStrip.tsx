import { useState } from "react";
import { getHealth } from "../api/client";
import type { Health } from "../api/types";
import { usePolling } from "../lib/usePolling";

const POLL_MS = Number(import.meta.env?.VITE_HEALTH_POLL_MS) || 3000;

/** Top bar: polls GET /health and shows API / model / board state at a glance. */
export function HealthStrip({ intervalMs = POLL_MS }: { intervalMs?: number }) {
  const [health, setHealth] = useState<Health | null>(null);
  const [error, setError] = useState<string | null>(null);

  usePolling(async (signal) => {
    try {
      setHealth(await getHealth(signal));
      setError(null);
    } catch (e) {
      if (signal.aborted) return; // unmounted, ignore
      setHealth(null); // API tắt thì xóa đèn xanh cũ
      // API down -> don't keep showing stale green lights
      setError(e instanceof Error ? e.message : "unreachable");
    }
  }, intervalMs);

  return (
    <header className="strip" role="status" aria-label="backend health">
      <strong className="brand">GestureLink</strong>
      {health ? (
        <>
          <Pill ok label="API" value={`v${health.version}`} />
          <Pill
            ok={health.model_loaded}
            label="model"
            value={
              health.model_loaded
                ? `${health.num_labels} labels` +
                  (health.val_accuracy != null ? `, val acc ${(health.val_accuracy * 100).toFixed(1)}%` : "")
                : "not loaded"
            }
          />
          <Pill
            ok={health.board.connected}
            label="board"
            value={
              health.board.connected
                ? health.board.mock
                  ? "mock"
                  : (health.board.port ?? "connected")
                : "disconnected"
            }
          />
          <span className="muted">min conf {health.min_confidence}</span>
        </>
      ) : (
        <Pill ok={false} label="API" value={error ?? "connecting..."} />
      )}
    </header>
  );
}

function Pill({ ok, label, value }: { ok: boolean; label: string; value: string }) {
  return (
    <span className={`pill ${ok ? "pill-ok" : "pill-bad"}`}>
      <span className="dot" aria-hidden />
      {label}: {value}
    </span>
  );
}
