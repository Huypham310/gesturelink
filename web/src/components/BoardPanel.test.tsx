import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { BoardPanel } from "./BoardPanel";

// tiny stateful fake of the board endpoints
function fakeBoard() {
  let info = { connected: false, mock: false, port: null as string | null };
  const calls: { url: string; body?: unknown }[] = [];
  const fn = vi.fn(async (url: string, init?: RequestInit) => {
    const body = init?.body ? JSON.parse(init.body as string) : undefined;
    calls.push({ url, body });
    const json = (b: unknown) => new Response(JSON.stringify(b), { status: 200 });
    if (url.endsWith("/board/connect")) {
      info = { connected: true, mock: !!body.mock, port: body.mock ? "mock" : (body.port ?? "COM3") };
      return json(info);
    }
    if (url.endsWith("/board/disconnect")) {
      info = { connected: false, mock: false, port: null };
      return json(info);
    }
    if (url.endsWith("/board/status")) return json({ servo: 90, led: 3, uptime_ms: 1500 });
    if (url.endsWith("/board/command"))
      return json({ action: body, reply: "OK SERVO " + body.degrees });
    return json(info); // GET /board
  });
  vi.stubGlobal("fetch", fn);
  return calls;
}

describe("BoardPanel", () => {
  it("connects to the mock board, sends a command and disconnects", async () => {
    const calls = fakeBoard();
    const user = userEvent.setup();
    render(<BoardPanel />);

    expect(await screen.findByLabelText("board state")).toHaveTextContent("disconnected");
    await user.click(screen.getByRole("button", { name: "Connect" }));

    await waitFor(() => expect(screen.getByLabelText("board state")).toHaveTextContent("connected (mock)"));
    expect(calls.find((c) => c.url.endsWith("/board/connect"))?.body).toEqual({ mock: true });
    expect(await screen.findByText(/servo 90/)).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Send" }));
    expect(await screen.findByText("OK SERVO 90")).toBeInTheDocument();
    expect(calls.find((c) => c.url.endsWith("/board/command"))?.body).toEqual({ type: "servo", degrees: 90 });

    await user.click(screen.getByRole("button", { name: "Disconnect" }));
    await waitFor(() => expect(screen.getByLabelText("board state")).toHaveTextContent("disconnected"));
  });

  it("needs a port name in port mode", async () => {
    fakeBoard();
    const user = userEvent.setup();
    render(<BoardPanel />);
    await screen.findByLabelText("board state");
    await user.selectOptions(screen.getByLabelText(/Connect to/), "port");
    expect(screen.getByRole("button", { name: "Connect" })).toBeDisabled();
    await user.type(screen.getByLabelText("serial port"), "COM7");
    expect(screen.getByRole("button", { name: "Connect" })).toBeEnabled();
  });
});
