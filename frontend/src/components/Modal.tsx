import { RefObject, useEffect, useRef } from "react";

const FOCUSABLE =
  'a[href], button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])';

const activeModals: Array<RefObject<HTMLElement | null>> = [];

/**
 * Traps Tab focus inside a dialog element, closes on Escape (when ``onClose`` is passed),
 * and restores focus to the triggering element on unmount. Uses a stack so nested modals
 * do not fight over Tab/Escape, and stabilizes ``onClose`` across parent re-renders.
 */
export function useModalFocusTrap(ref: RefObject<HTMLElement | null>, onClose?: () => void) {
  const onCloseRef = useRef(onClose);
  onCloseRef.current = onClose;

  useEffect(() => {
    activeModals.push(ref);
    const prev = document.activeElement as HTMLElement | null;
    const el = ref.current;
    if (el && !el.contains(document.activeElement)) {
      const first = el.querySelector<HTMLElement>(FOCUSABLE);
      first?.focus();
    }
    const onKey = (event: KeyboardEvent) => {
      if (activeModals[activeModals.length - 1] !== ref) return;
      if (event.key === "Escape" && onCloseRef.current) {
        event.preventDefault();
        onCloseRef.current();
        return;
      }
      if (event.key !== "Tab" || !ref.current) return;
      const focusables = [...ref.current.querySelectorAll<HTMLElement>(FOCUSABLE)].filter(
        (node) => node.offsetParent !== null || node === document.activeElement,
      );
      if (!focusables.length) return;
      const first = focusables[0];
      const last = focusables[focusables.length - 1];
      if (event.shiftKey) {
        if (document.activeElement === first || !ref.current.contains(document.activeElement)) {
          event.preventDefault();
          last.focus();
        }
      } else if (document.activeElement === last || !ref.current.contains(document.activeElement)) {
        event.preventDefault();
        first.focus();
      }
    };
    window.addEventListener("keydown", onKey, true);
    return () => {
      const idx = activeModals.lastIndexOf(ref);
      if (idx >= 0) activeModals.splice(idx, 1);
      window.removeEventListener("keydown", onKey, true);
      prev?.focus?.();
    };
  }, [ref]);
}
