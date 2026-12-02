import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { PredictPanel } from "./PredictPanel";

const response = {
  label: "fist",
  label_id: 1,
  confidence: 0.91,
  probabilities: { open_palm: 0.05, fist: 0.91, none: 0.04 },
  accepted: true,
  latency_ms: 0.42,
  executed: [{ action: { type: "servo", degrees: 0 }, reply: "OK SERVO 0" }],
};

describe("PredictPanel", () => {
  it("loads a sample, posts it and shows the result", async () => {
    const fetchMock = vi.fn().mockResolvedValue(new Response(JSON.stringify(response), { status: 200 }));
    vi.stubGlobal("fetch", fetchMock);
    const user = userEvent.setup();
    render(<PredictPanel />);

    await user.click(screen.getByRole("button", { name: "Load sample" }));
    await user.click(screen.getByLabelText(/send to board/));
    await user.click(screen.getByRole("button", { name: "Predict" }));

    expect(await screen.findByTestId("label")).toHaveTextContent("fist");
    expect(screen.getByText("91.0%", { selector: "span:not(.bar-val)" })).toBeInTheDocument();
    expect(screen.getByText("accepted")).toBeInTheDocument();
    expect(screen.getByText(/0.42 ms/)).toBeInTheDocument();
    expect(screen.getByText("OK SERVO 0")).toBeInTheDocument();

    const body = JSON.parse(fetchMock.mock.calls[0][1].body);
    expect(body.landmarks).toHaveLength(21);
    expect(body.execute).toBe(true);
    expect(body.handedness).toBe("Right"); // taken from the sample
  });

  it("flags a bad paste without calling the API", async () => {
    const fetchMock = vi.fn();
    vi.stubGlobal("fetch", fetchMock);
    const user = userEvent.setup();
    render(<PredictPanel />);

    await user.type(screen.getByLabelText("landmarks JSON"), "nope");
    await user.click(screen.getByRole("button", { name: "Predict" }));

    expect(await screen.findByRole("alert")).toHaveTextContent("not valid JSON");
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it("shows the server error (e.g. no model)", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(new Response(JSON.stringify({ detail: "no model loaded" }), { status: 503 })),
    );
    const user = userEvent.setup();
    render(<PredictPanel />);
    await user.click(screen.getByRole("button", { name: "Load sample" }));
    await user.click(screen.getByRole("button", { name: "Predict" }));
    await waitFor(() => expect(screen.getByRole("alert")).toHaveTextContent("no model loaded"));
  });
});
