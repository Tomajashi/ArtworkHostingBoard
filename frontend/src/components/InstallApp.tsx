import { useState, useSyncExternalStore } from "react";

/** Chrome's install event; TypeScript's DOM types don't have it. */
interface BeforeInstallPromptEvent extends Event {
  prompt(): Promise<void>;
  readonly userChoice: Promise<{ outcome: "accepted" | "dismissed"; platform: string }>;
}

type InstallState = { prompt: BeforeInstallPromptEvent | null; installed: boolean };

// Module-level store: Chrome fires beforeinstallprompt once per page load, often before any page that
// shows the button has rendered, so main.tsx starts listening before React does.
let state: InstallState = { prompt: null, installed: false };
const listeners = new Set<() => void>();
const update = (patch: Partial<InstallState>) => {
  state = { ...state, ...patch };
  listeners.forEach((listener) => listener());
};
const subscribe = (listener: () => void) => {
  listeners.add(listener);
  return () => listeners.delete(listener);
};

const STANDALONE = "(display-mode: standalone), (display-mode: fullscreen)";
const runningInstalled = () =>
  window.matchMedia?.(STANDALONE).matches || (navigator as Navigator & { standalone?: boolean }).standalone === true;

let listening = false;

/** Call once from main.tsx, before rendering. */
export function listenForInstallPrompt() {
  if (listening) return;
  listening = true;
  update({ installed: runningInstalled() });
  // Not preventDefault(): Chrome keeps its own "Install app" hint, and prompt() still works on the saved event.
  window.addEventListener("beforeinstallprompt", (event) => update({ prompt: event as BeforeInstallPromptEvent }));
  window.addEventListener("appinstalled", () => update({ prompt: null, installed: true }));
  window.matchMedia?.(STANDALONE).addEventListener?.("change", (event) => {
    if (event.matches) update({ installed: true });
  });
}

/** "Install app" for the phone: Chrome's install dialog when it offers one, otherwise what to do instead. */
export function InstallApp() {
  const { prompt, installed } = useSyncExternalStore(subscribe, () => state);
  const [dismissed, setDismissed] = useState(false);

  if (installed) {
    return (
      <div className="install-app" data-state="installed">
        <p>
          <b>Installed.</b> Artwork Board is already on this device; open it from the home screen or app drawer.
        </p>
      </div>
    );
  }
  if (!window.isSecureContext) {
    return (
      <div className="install-app" data-state="insecure">
        <p>
          <b>Installing needs HTTPS.</b> Android only installs web apps from a secure <code>https://</code> address, and
          this page was opened over plain <code>{window.location.protocol}//</code>. Open the board at its HTTPS address
          on your phone, then install it from there.
        </p>
      </div>
    );
  }

  const install = async () => {
    if (!prompt) return;
    await prompt.prompt();
    const { outcome } = await prompt.userChoice;
    update({ prompt: null }); // Chrome's event works once; it fires again on the next page load
    if (outcome === "dismissed") setDismissed(true);
  };

  return (
    <div className="install-app" data-state={prompt ? "ready" : "manual"}>
      {prompt && (
        <button className="primary" onClick={() => void install()}>
          Install app
        </button>
      )}
      <p className="muted">
        {prompt
          ? "Adds Artwork Board to your home screen. It opens full screen, like an app."
          : dismissed
            ? "Not installed. To install it later, use the browser menu (⋮) → Install app, or reload this page."
            : "To install, open the browser menu (⋮) and choose Install app or Add to Home screen."}
      </p>
    </div>
  );
}
