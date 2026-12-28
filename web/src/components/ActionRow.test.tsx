import { fireEvent, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import type { Action } from "../api/types";
import { ActionRow } from "./ActionRow";

function setup(action: Action, extra: Partial<React.ComponentProps<typeof ActionRow>> = {}) {
  const onChange = vi.fn();
  render(<ActionRow action={action} onChange={onChange} {...extra} />);
  return onChange;
}

describe("ActionRow", () => {
  it("shows only the servo field for a servo action", () => {
    setup({ type: "servo", degrees: 45 });
    expect(screen.getByLabelText(/degrees/)).toHaveValue(45);
    expect(screen.queryByLabelText(/row/)).not.toBeInTheDocument();
    expect(screen.queryByLabelText(/text/)).not.toBeInTheDocument();
  });

  it("reports a servo edit as a number", () => {
    const onChange = setup({ type: "servo", degrees: 45 });
    fireEvent.change(screen.getByLabelText(/degrees/), { target: { value: "120" } });
    expect(onChange).toHaveBeenCalledWith({ type: "servo", degrees: 120 });
  });

  it("turns a cleared servo input into NaN so validation can complain", () => {
    const onChange = setup({ type: "servo", degrees: 45 });
    fireEvent.change(screen.getByLabelText(/degrees/), { target: { value: "" } });
    expect(onChange.mock.calls[0][0].degrees).toBeNaN();
  });

  it("renders an empty box when degrees is NaN", () => {
    setup({ type: "servo", degrees: NaN });
    expect(screen.getByLabelText(/degrees/)).toHaveValue(null);
  });

  it("parses led text: words stay words, digits become numbers, junk becomes NaN", () => {
    const onChange = setup({ type: "led", value: "on" });
    const input = screen.getByLabelText(/value/);
    expect(input).toHaveValue("on");
    fireEvent.change(input, { target: { value: "OFF" } });
    expect(onChange).toHaveBeenLastCalledWith({ type: "led", value: "off" });
    fireEvent.change(input, { target: { value: "5" } });
    expect(onChange).toHaveBeenLastCalledWith({ type: "led", value: 5 });
    fireEvent.change(input, { target: { value: "x1" } });
    expect(onChange.mock.lastCall![0].value).toBeNaN();
  });

  it("edits lcd row and text", async () => {
    const onChange = setup({ type: "lcd", row: 0, text: "hi" });
    expect(screen.getByLabelText(/text/)).toHaveValue("hi");
    await userEvent.selectOptions(screen.getByLabelText(/row/), "1");
    expect(onChange).toHaveBeenLastCalledWith({ type: "lcd", row: 1, text: "hi" });
    fireEvent.change(screen.getByLabelText(/text/), { target: { value: "bye" } });
    expect(onChange).toHaveBeenLastCalledWith({ type: "lcd", row: 0, text: "bye" });
  });

  it("limits the lcd text length in the input", () => {
    setup({ type: "lcd", row: 0, text: "" });
    expect(screen.getByLabelText(/text/)).toHaveAttribute("maxlength", "64");
  });

  it("switching type replaces the action with that type's defaults", async () => {
    const onChange = setup({ type: "servo", degrees: 10 });
    await userEvent.selectOptions(screen.getByLabelText("action type"), "lcd");
    expect(onChange).toHaveBeenCalledWith({ type: "lcd", row: 0, text: "{label}" });
  });

  it("does nothing when the same type is picked again", () => {
    const onChange = setup({ type: "servo", degrees: 10 });
    fireEvent.change(screen.getByLabelText("action type"), { target: { value: "servo" } });
    expect(onChange).not.toHaveBeenCalled();
  });

  it("only shows the remove button when onRemove is given", async () => {
    const { unmount } = render(<ActionRow action={{ type: "servo", degrees: 1 }} onChange={vi.fn()} />);
    expect(screen.queryByLabelText("remove action")).not.toBeInTheDocument();
    unmount();

    const onRemove = vi.fn();
    render(<ActionRow action={{ type: "servo", degrees: 1 }} onChange={vi.fn()} onRemove={onRemove} />);
    await userEvent.click(screen.getByLabelText("remove action"));
    expect(onRemove).toHaveBeenCalledTimes(1);
  });

  it("shows the validation error as an alert", () => {
    setup({ type: "servo", degrees: 999 }, { error: "servo degrees must be a whole number 0-180" });
    expect(screen.getByRole("alert")).toHaveTextContent("0-180");
  });

  it("has no alert when there is no error", () => {
    setup({ type: "servo", degrees: 10 }, { error: null });
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });
});
