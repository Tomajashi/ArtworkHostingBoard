import { createContext, useContext } from "react";
import { Rating } from "./api";

export type SafeMode = {
  enabled: boolean;
  style: "hide" | "blur";
  ceiling: Rating;
  set: (patch: Partial<Pick<SafeMode, "enabled" | "style">>) => void;
};

export const SafeContext = createContext<SafeMode>({
  enabled: false,
  style: "hide",
  ceiling: "sensitive",
  set: () => undefined,
});

export const useSafeMode = () => useContext(SafeContext);

export function loadSafePrefs(defaults: { enabled: boolean; style: "hide" | "blur" }) {
  try {
    const raw = localStorage.getItem("board-safe");
    if (raw) return { ...defaults, ...JSON.parse(raw) } as typeof defaults;
  } catch {
    /* storage unavailable */
  }
  return defaults;
}

export function syncSafeCookie(enabled: boolean) {
  const secure = window.location.protocol === "https:" ? "; secure" : "";
  document.cookie = `safe_mode=${enabled ? "1" : "0"}; path=/; max-age=31536000; samesite=lax${secure}`;
}

export function saveSafePrefs(prefs: { enabled: boolean; style: "hide" | "blur" }) {
  try {
    localStorage.setItem("board-safe", JSON.stringify(prefs));
  } catch {
    /* storage unavailable */
  }
  // the server reads this cookie when a request does not say otherwise
  syncSafeCookie(prefs.enabled);
}
