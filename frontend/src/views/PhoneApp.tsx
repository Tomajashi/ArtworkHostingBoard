import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import qrcode from "qrcode-generator";
import { useMemo, useState } from "react";
import { api, put } from "../api";
import { InstallApp } from "../components/InstallApp";
import { useNotice } from "../notice";

type PhoneStatus = {
  enabled: boolean;
  port: number;
  addresses: string[];
  names: string[];
  expires: string | null;
  fingerprint: string | null;
  openssl: boolean;
  ca_warning?: string | null;
};

const LOCAL = new Set(["localhost", "127.0.0.1", "[::1]", "::1"]);

/** A QR code drawn as SVG squares (no HTML injection, crisp at any size). */
export function QrCode({ text, label }: { text: string; label: string }) {
  const path = useMemo(() => {
    const qr = qrcode(0, "M");
    qr.addData(text);
    qr.make();
    const n = qr.getModuleCount();
    let d = "";
    for (let row = 0; row < n; row++) for (let col = 0; col < n; col++) if (qr.isDark(row, col)) d += `M${col + 4} ${row + 4}h1v1h-1z`;
    return { d, size: n + 8 };
  }, [text]);
  return (
    <svg className="qr" viewBox={`0 0 ${path.size} ${path.size}`} role="img" aria-label={label} shapeRendering="crispEdges">
      <rect width={path.size} height={path.size} fill="#fff" />
      <path d={path.d} fill="#000" />
    </svg>
  );
}

/** ``path`` on this board, as the phone reaches it (its address; optionally another scheme/port). */
function onPhone(path: string, host: string | null, protocol?: string, port?: number | string): string {
  const page = new URL(window.location.href);
  page.hash = "";
  page.search = "";
  const url = new URL(path, page);
  if (protocol) url.protocol = protocol;
  if (port !== undefined) url.port = String(port);
  if (host) url.hostname = host.includes(":") ? `[${host}]` : host;
  return url.href;
}

/** Settings -> Phone app: install the board on Android (HTTPS with the board's own certificate). */
export function PhonePanel() {
  const qc = useQueryClient();
  const notice = useNotice();
  const status = useQuery({ queryKey: ["phone"], queryFn: () => api<PhoneStatus>("/api/phone") });
  const [text, setText] = useState<string | null>(null);
  const save = useMutation({
    mutationFn: (addresses: string[]) => put<PhoneStatus>("/api/phone/addresses", { addresses }),
    onSuccess: (s) => {
      qc.setQueryData(["phone"], s);
      setText(null);
      notice(`The certificate now covers ${s.addresses.join(", ") || "localhost only"}.`);
    },
    onError: (e) => notice(e.message),
  });
  const s = status.data;
  if (!s) return null;

  const here = window.location.hostname.replace(/^\[|\]$/g, "");
  const local = LOCAL.has(here);
  const value = text ?? (s.addresses.length ? s.addresses.join(", ") : local ? "" : here);
  const host = s.addresses[0] ?? null;
  // A new phone does not trust the board's private CA yet, so download ca.crt over HTTP
  // whenever we are currently viewing the board on its self-signed HTTPS port.
  const certUrl =
    window.location.protocol === "https:" && String(window.location.port) === String(s.port)
      ? onPhone("api/phone/ca.crt", host, "http:", window.location.port === "8443" ? 8000 : "")
      : onPhone("api/phone/ca.crt", host);
  const httpsUrl = onPhone("./", host, "https:", s.port);
  const covered = host !== null || (!local && s.names.includes(here));

  return (
    <div className="panel phone-panel" data-testid="phone-panel">
      <h2>Phone app</h2>
      <p className="muted">
        Android installs the board as an app only from an <code>https://</code> address. The board makes its own certificate for that;
        your phone has to trust it once.
      </p>
      {!s.openssl && <p className="error">HTTPS is unavailable: the openssl command is missing from this image.</p>}
      {s.openssl && !s.enabled && (
        <p className="error">
          HTTPS is switched off (<code>HTTPS_LISTEN_PORT=0</code>). Remove that setting and restart the board.
        </p>
      )}
      {s.ca_warning && <p className="warning-box">{s.ca_warning}</p>}

      <section className="library-section">
        <h3>1 · The address your phone uses</h3>
        <form
          className="phone-address"
          onSubmit={(e) => {
            e.preventDefault();
            save.mutate(value.split(/[\s,]+/).filter(Boolean));
          }}
        >
          <input
            value={value}
            onChange={(e) => setText(e.target.value)}
            placeholder="192.168.1.20, truenas.local"
            aria-label="Addresses the phone uses"
          />
          <button className="primary" disabled={save.isPending || !value.trim()}>
            {s.addresses.length ? "Update certificate" : "Make certificate"}
          </button>
        </form>
        <p className="muted">
          This machine&apos;s address on your home network, e.g. <code>192.168.1.20</code> or <code>truenas.local</code>; several are
          fine (a Tailscale address too).
          {local && (
            <>
              {" "}
              You opened the board as <code>{here}</code>, which the phone can&apos;t use: on Windows, <code>ipconfig</code> shows the IPv4
              address.
            </>
          )}
        </p>
        <p className="muted small">
          Covered now: {s.names.join(", ")}
          {s.expires && ` · renews itself before ${new Date(s.expires).toLocaleDateString()}`}
        </p>
      </section>

      {covered && s.enabled && (
        <>
          <section className="library-section">
            <h3>2 · Trust the certificate on the phone</h3>
            <div className="phone-step">
              <QrCode text={certUrl} label="QR code: download the certificate" />
              <div>
                <ol>
                  <li>Scan the code with the phone&apos;s camera (or open the link below). It downloads <code>artwork-board-ca.crt</code>.</li>
                  <li>
                    On the phone open <b>Settings → Security &amp; privacy → More security settings → Encryption &amp; credentials → Install a
                    certificate → CA certificate</b>, confirm, and pick the file from Downloads.
                  </li>
                  <li>Android shows the certificate&apos;s fingerprint while installing; it should end in {s.fingerprint?.slice(-11)}.</li>
                </ol>
                <a className="secondary button-link" href={certUrl} download>
                  Download certificate
                </a>
                {s.fingerprint && (
                  <details>
                    <summary>Full SHA-256 fingerprint</summary>
                    <code className="fingerprint">{s.fingerprint}</code>
                  </details>
                )}
              </div>
            </div>
          </section>

          <section className="library-section">
            <h3>3 · Open it over HTTPS and install</h3>
            <div className="phone-step">
              <QrCode text={httpsUrl} label="QR code: open the board over HTTPS" />
              <div>
                <p>
                  Open <a href={httpsUrl}>{httpsUrl}</a> on the phone, sign in, and choose <b>Install app</b> (or ⋮ → Install app in
                  Chrome).
                </p>
                <InstallApp />
              </div>
            </div>
          </section>
        </>
      )}

      <details className="phone-more">
        <summary>Other ways to get HTTPS</summary>
        <p className="muted">
          <b>Tailscale:</b> <code>tailscale serve --bg 8000</code> on the machine running the board gives it a trusted <code>https://</code>{" "}
          address that also works away from home, without installing a certificate. <b>Your own domain:</b> a reverse proxy (Caddy, Nginx
          Proxy Manager, Traefik) in front of port 8000 does the same with a public certificate.
        </p>
      </details>
    </div>
  );
}
