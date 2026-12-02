import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { MappingEditor } from "./MappingEditor";

const mapping = {
  fist: [{ type: "servo", degrees: 0 }],
  peace: [],
};
const gestures = [
  { id: 0, name: "fist", description: "fingers curled", actions: mapping.fist },
  { id: 1, name: "peace", description: "V sign", actions: [] },
];

// answer by URL + method, like the real backend would
function fakeApi(putReply: unknown = [{ type: "servo", degrees: 30 }]) {
  const fn = vi.fn(async (url: string, init?: RequestInit) => {
    const json = (b: unknown) => new Response(JSON.stringify(b), { status: 200 });
    if (init?.method === "PUT") return json(putReply);
    if (url.endsWith("/mapping")) return json(mapping);
    if (url.endsWith("/gestures")) return json(gestures);
    return new Response("{}", { status: 404 });
  });
  vi.stubGlobal("fetch", fn);
  return fn;
}

describe("MappingEditor", () => {
  it("loads the mapping and saves an edited servo angle", async () => {
    const fetchMock = fakeApi();
    const user = userEvent.setup();
    render(<MappingEditor />);

    const degrees = await screen.findByLabelText(/degrees/);
    expect(degrees).toHaveValue(0);
    expect(screen.getByText("fingers curled")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Save" })).toBeDisabled(); // nothing changed yet

    await user.clear(degrees);
    await user.type(degrees, "30");
    await user.click(screen.getByRole("button", { name: "Save" }));

    await waitFor(() => expect(screen.getByRole("status")).toHaveTextContent("saved fist"));
    const put = fetchMock.mock.calls.find((c) => c[1]?.method === "PUT")!;
    expect(put[0]).toBe("/api/mapping/fist");
    expect(JSON.parse(put[1]!.body as string)).toEqual({ actions: [{ type: "servo", degrees: 30 }] });
  });

  it("blocks saving an out-of-range value", async () => {
    fakeApi();
    const user = userEvent.setup();
    render(<MappingEditor />);

    const degrees = await screen.findByLabelText(/degrees/);
    await user.clear(degrees);
    await user.type(degrees, "400");

    expect(screen.getByRole("alert")).toHaveTextContent("0-180");
    expect(screen.getByRole("button", { name: "Save" })).toBeDisabled();
  });

  it("adds an action to an empty gesture", async () => {
    fakeApi();
    const user = userEvent.setup();
    render(<MappingEditor />);

    await screen.findByLabelText(/degrees/);
    await user.selectOptions(screen.getByRole("combobox", { name: "Gesture" }), "peace");
    expect(screen.getByText(/does nothing/)).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "+ add action" }));
    expect(screen.getByLabelText("action type")).toHaveValue("servo");
  });
});

