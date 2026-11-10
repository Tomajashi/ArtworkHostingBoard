import { MouseEvent, useRef } from "react";

/**
 * One click on a selectable grid. A plain click ticks or unticks `id` and makes it the anchor.
 * A Shift-click gives everything from the anchor to `id` (in `order`, both ends included) the
 * anchor's state: ticked when the anchor is ticked, unticked when it was just unticked. The rest
 * of the selection is kept, and the anchor stays where it was.
 *
 * `order` is every loaded item in the order the grid shows them, not just the rows in the DOM.
 */
export function rangePick(
  order: number[],
  selected: Set<number>,
  anchor: number | null,
  id: number,
  shift: boolean,
): { next: Set<number>; anchor: number } {
  const next = new Set(selected);
  const from = shift && anchor !== null ? order.indexOf(anchor) : -1;
  const to = order.indexOf(id);
  if (from < 0 || to < 0) {
    // no anchor yet (or it is no longer in the grid): behaves like a plain click
    if (next.has(id)) next.delete(id);
    else next.add(id);
    return { next, anchor: id };
  }
  const on = selected.has(anchor!);
  for (const x of order.slice(Math.min(from, to), Math.max(from, to) + 1)) {
    if (on) next.add(x);
    else next.delete(x);
  }
  return { next, anchor: anchor! };
}

/** `pick(id, event.shiftKey)` for a grid whose selection lives in the caller's state. */
export function useRangeSelect(order: number[], selected: Set<number>, onChange: (next: Set<number>) => void) {
  const anchor = useRef<number | null>(null);
  return (id: number, shift: boolean) => {
    const result = rangePick(order, selected, anchor.current, id, shift);
    anchor.current = result.anchor;
    onChange(result.next);
  };
}

/** onMouseDown for a selectable grid: a Shift-click must not extend the browser's text selection. */
export function noShiftTextSelect(event: MouseEvent) {
  if (event.shiftKey) event.preventDefault();
}
