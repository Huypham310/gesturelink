import { render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import App from "./App";

// every endpoint answers with something harmless, we only check the layout wires up
function stubBackend() {
  const fn = vi.fn(async (url: string) => {
    let body: unknown = {};
    if (url.endsWith("/health"))
      body = {
        status: "ok",
        version: "0.1.0",
        model_loaded: true,
        num_labels: 7,
        val_accuracy: 0.9,
        min_confidence: 0.6,
        board: { connected: false, mock: false, port: null },
      };
    else if (url.endsWith("/board")) body = { connected: false, mock: false, port: null };
    else if (url.endsWith("/gestures") || url.endsWith("/labels")) body = [];
    else if (url.endsWith("/mapping")) body = {};
    return new Response(JSON.stringify(body), { status: 200 });
  });
  vi.stubGlobal("fetch", fn);
  return fn;
}

describe("App", () => {
  it("renders the health strip and all three panels, and polls the backend", async () => {
    const fetchMock = stubBackend();
    render(<App />);
    expect(await screen.findByText(/7 labels, val acc 90.0%/)).toBeInTheDocument();
    expect(screen.getByLabelText("board state")).toBeInTheDocument();
    const urls = fetchMock.mock.calls.map((c) => c[0] as string);
    expect(urls.some((u) => u.endsWith("/health"))).toBe(true);
    expect(urls.some((u) => u.endsWith("/board"))).toBe(true);
  });
});
