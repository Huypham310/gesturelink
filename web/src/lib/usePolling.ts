// Run `fn` now and then every `intervalMs`. Used by the health strip.
import { useEffect, useRef } from "react";

export function usePolling(fn: (signal: AbortSignal) => Promise<void> | void, intervalMs: number): void {
  // giữ callback mới nhất mà không reset timer
  // keep the latest callback without restarting the timer on every render
  const saved = useRef(fn);
  saved.current = fn;

  useEffect(() => {
    const ctrl = new AbortController();
    const tick = () => void saved.current(ctrl.signal);
    tick();
    const id = setInterval(tick, intervalMs);
    return () => {
      clearInterval(id);
      ctrl.abort();
    };
  }, [intervalMs]);
}
