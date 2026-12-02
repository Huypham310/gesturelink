import { render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { HealthStrip } from "./HealthStrip";

const health = {
  status: "ok",
  version: "0.1.0",
  model_loaded: true,
  num_labels: 7,
  val_accuracy: 0.964,
  min_confidence: 0.6,
  board: { connected: true, mock: true, port: "mock" },
};

describe("HealthStrip", () => {
  it("shows model and board state from /health", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response(JSON.stringify(health), { status: 200 })));
    render(<HealthStrip intervalMs={60_000} />);
    expect(await screen.findByText(/7 labels, val acc 96.4%/)).toBeInTheDocument();
    expect(screen.getByText(/board: mock/)).toBeInTheDocument();
  });

  it("shows the API as down when the request fails", async () => {
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new TypeError("Failed to fetch")));
    render(<HealthStrip intervalMs={60_000} />);
    expect(await screen.findByText(/cannot reach the API/)).toBeInTheDocument();
  });
});
