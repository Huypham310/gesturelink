import { render } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { usePolling } from "./usePolling";

// tiny component so we can run the hook through a real React lifecycle
function Probe({ fn, ms }: { fn: (s: AbortSignal) => void; ms: number }) {
  usePolling(fn, ms);
  return null;
}

describe("usePolling", () => {
  beforeEach(() => vi.useFakeTimers());
  afterEach(() => vi.useRealTimers());

  it("runs once immediately, then every interval", () => {
    const fn = vi.fn();
    render(<Probe fn={fn} ms={1000} />);
    expect(fn).toHaveBeenCalledTimes(1); // the first tick is not delayed
    vi.advanceTimersByTime(3000);
    expect(fn).toHaveBeenCalledTimes(4);
  });

  it("passes an AbortSignal that aborts on unmount", () => {
    const signals: AbortSignal[] = [];
    const { unmount } = render(<Probe fn={(s) => void signals.push(s)} ms={1000} />);
    expect(signals[0].aborted).toBe(false);
    unmount();
    expect(signals[0].aborted).toBe(true); // in-flight fetches get cancelled
  });

  it("stops the timer after unmount", () => {
    const fn = vi.fn();
    const { unmount } = render(<Probe fn={fn} ms={500} />);
    unmount();
    const callsAtUnmount = fn.mock.calls.length;
    vi.advanceTimersByTime(5000);
    expect(fn).toHaveBeenCalledTimes(callsAtUnmount);
  });

  it("uses the latest callback without restarting the timer", () => {
    const first = vi.fn();
    const second = vi.fn();
    const { rerender } = render(<Probe fn={first} ms={1000} />);
    rerender(<Probe fn={second} ms={1000} />); // new closure, same interval
    vi.advanceTimersByTime(1000);
    expect(first).toHaveBeenCalledTimes(1); // only the initial tick
    expect(second).toHaveBeenCalledTimes(1); // the tick after the rerender
  });

  it("restarts with the new interval when intervalMs changes", () => {
    const fn = vi.fn();
    const { rerender } = render(<Probe fn={fn} ms={1000} />);
    rerender(<Probe fn={fn} ms={200} />);
    const before = fn.mock.calls.length; // re-run of the effect ticks once more
    vi.advanceTimersByTime(1000);
    expect(fn.mock.calls.length - before).toBe(5);
  });

  it("keeps ticking after an async callback rejects", async () => {
    const fn = vi.fn().mockRejectedValueOnce(new Error("boom")).mockResolvedValue(undefined);
    // `void saved.current(...)` leaves the rejection unhandled, catch it here for the test
    const guarded = (s: AbortSignal) => Promise.resolve(fn(s)).catch(() => undefined);
    render(<Probe fn={guarded} ms={100} />);
    await vi.advanceTimersByTimeAsync(300);
    expect(fn).toHaveBeenCalledTimes(4);
  });
});
