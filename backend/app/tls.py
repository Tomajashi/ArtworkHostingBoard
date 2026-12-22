"""HTTPS for the phone app: a private certificate authority and a certificate for this board.

Android only installs a web app over HTTPS. A board on a home network has no public domain
for a real certificate, so it makes its own: a small certificate authority (created once,
kept in ``/data/tls``) and, signed by it, a certificate for the addresses the phone uses
(``192.168.1.20``, ``truenas.local``). After the CA certificate is installed on the phone
(Settings -> Security -> Install a certificate -> CA certificate), Chrome trusts
``https://<address>:8443`` and offers to install the app.

Certificates are made with the ``openssl`` command (in the image, and in Git for Windows), so
no Python crypto package is needed. The HTTPS listener (``board serve``) keeps its
``ssl.SSLContext`` in :data:`live_contexts`; issuing a new certificate reloads it in place, so
new connections use it without a restart.
"""

from __future__ import annotations

import contextlib
import datetime as dt
import hashlib
import ipaddress
import json
import logging
import os
import re
import secrets
import shutil
import ssl
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Any

from .settings import settings

log = logging.getLogger(__name__)

CA_DAYS = 3650
CERT_DAYS = 397  # Chrome's limit for publicly trusted certificates; harmless here
RENEW_DAYS = 30  # issue a fresh certificate when the current one has less left
MAX_ADDRESSES = 8
ALWAYS = ("localhost", "127.0.0.1")
_HOSTNAME = re.compile(
    r"^(?=.{1,253}$)[A-Za-z0-9]([A-Za-z0-9-]{0,62}[A-Za-z0-9])?(\.[A-Za-z0-9]([A-Za-z0-9-]{0,62}[A-Za-z0-9])?)*$"
)

live_contexts: list[ssl.SSLContext] = []  # contexts of running HTTPS listeners
_lock = threading.RLock()


class TlsError(RuntimeError):
    """Certificates could not be made; the message is shown to the user."""


def tls_dir() -> Path:
    return settings.data_path / "tls"


def ca_cert() -> Path:
    return tls_dir() / "ca.crt"


def ca_key() -> Path:
    return tls_dir() / "ca.key"


def server_cert() -> Path:
    return tls_dir() / "server.crt"


def server_key() -> Path:
    return tls_dir() / "server.key"


def _addresses_file() -> Path:
    return tls_dir() / "addresses.json"


def available() -> bool:
    return shutil.which("openssl") is not None


# --------------------------------------------------------------------------- addresses


def clean_addresses(values: list[str], *, enforce_limit: bool = True) -> list[str]:
    """Host names and IP addresses the phone may use, normalised; raises on anything else."""
    out: list[str] = []
    for raw in values:
        text = str(raw).strip().lower()
        for prefix in ("https://", "http://"):
            text = text.removeprefix(prefix)
        text = text.split("/", 1)[0]
        if text.startswith("[") and "]" in text:  # [fe80::1]:8443
            text = text[1 : text.index("]")]
        elif text.count(":") == 1:  # host:port
            text = text.split(":", 1)[0]
        if not text:
            continue
        try:
            text = str(ipaddress.ip_address(text))
        except ValueError:
            if not _HOSTNAME.match(text):
                raise TlsError(f"{raw!r} is not a host name or an IP address") from None
        if text not in out:
            out.append(text)
    if enforce_limit and len(out) > MAX_ADDRESSES:
        raise TlsError(f"at most {MAX_ADDRESSES} addresses")
    return out


def addresses() -> list[str]:
    try:
        return clean_addresses(json.loads(_addresses_file().read_text(encoding="utf-8")))
    except (OSError, ValueError, TlsError):
        return []


# --------------------------------------------------------------------------- openssl


def _openssl(*args: str, cwd: Path) -> str:
    if not available():
        raise TlsError("the openssl command is missing, so no certificate can be made")
    done = subprocess.run(
        ["openssl", *args], cwd=cwd, capture_output=True, text=True, timeout=60, check=False
    )
    if done.returncode != 0:
        raise TlsError(f"openssl {args[0]} failed: {(done.stderr or done.stdout).strip()[:300]}")
    return done.stdout


def _private(path: Path) -> None:
    with contextlib.suppress(OSError):
        os.chmod(path, 0o600)


LOCAL_DNS_SUFFIXES = ("local", "localhost", "home.arpa", "home", "lan", "internal")
PRIVATE_IP_NETWORKS = (
    ipaddress.ip_network("127.0.0.0/8"),
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
    ipaddress.ip_network("fc00::/7"),
    ipaddress.ip_network("fe80::/10"),
)


def _name_constraints(extra_names: list[str] | None = None) -> str:
    """Restrict the private CA to local domains, private IPs, and configured hostnames."""
    entries = [f"permitted;DNS:{suffix}" for suffix in LOCAL_DNS_SUFFIXES]
    for net in PRIVATE_IP_NETWORKS:
        entries.append(f"permitted;IP:{net.network_address}/{net.netmask}")
    for name in clean_addresses(list(extra_names or ()), enforce_limit=False):
        if _is_ip(name):
            addr = ipaddress.ip_address(name)
            if not any(addr in net for net in PRIVATE_IP_NETWORKS):
                net = ipaddress.ip_network(f"{addr}/{addr.max_prefixlen}", strict=False)
                entries.append(f"permitted;IP:{net.network_address}/{net.netmask}")
        elif not any(name == s or name.endswith(f".{s}") for s in LOCAL_DNS_SUFFIXES):
            entries.append(f"permitted;DNS:{name}")
    return "critical, " + ", ".join(entries)


def ensure_ca(extra_names: list[str] | None = None) -> None:
    """Create the private certificate authority once (kept across restarts and updates)."""
    with _lock:
        if ca_cert().is_file() and ca_key().is_file():
            return
        folder = tls_dir()
        folder.mkdir(parents=True, exist_ok=True)
        tag = secrets.token_hex(3)
        constraints = _name_constraints(extra_names)
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            work = Path(tmp)
            config = work / "ca.cnf"
            config.write_text(
                "[req]\ndistinguished_name = dn\nprompt = no\n"
                f"[dn]\nCN = Artwork Board private CA {tag}\nO = Artwork Board\n"
                "[v3_ca]\nbasicConstraints = critical, CA:TRUE, pathlen:0\n"
                "keyUsage = critical, keyCertSign, cRLSign\nsubjectKeyIdentifier = hash\n"
                f"nameConstraints = {constraints}\n",
                encoding="utf-8",
            )
            _openssl(
                "req", "-x509", "-new", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:prime256v1",
                "-nodes", "-keyout", "ca.key", "-out", "ca.crt", "-days", str(CA_DAYS),
                "-config", str(config), "-extensions", "v3_ca", cwd=work,
            )  # fmt: skip
            _private(work / "ca.key")
            os.replace(work / "ca.key", ca_key())
            os.replace(work / "ca.crt", ca_cert())
        _private(ca_key())
        log.info("tls: created the board's private certificate authority")


def issue(names: list[str] | None = None) -> None:
    """Issue the server certificate for ``names`` (and localhost), signed by the CA."""
    with _lock:
        raw_names = list(names if names is not None else addresses())
        names = clean_addresses(raw_names)
        ensure_ca(names)
        everything = clean_addresses([*names, *ALWAYS], enforce_limit=False)
        dns = [n for n in everything if not _is_ip(n)]
        ips = [n for n in everything if _is_ip(n)]
        alt = [f"DNS.{i} = {n}" for i, n in enumerate(dns, 1)]
        alt += [f"IP.{i} = {n}" for i, n in enumerate(ips, 1)]
        folder = tls_dir()
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            work = Path(tmp)
            (work / "leaf.cnf").write_text(
                "[req]\ndistinguished_name = dn\nprompt = no\n"
                f"[dn]\nCN = {(names or list(ALWAYS))[0]}\nO = Artwork Board\n"
                "[v3_leaf]\nbasicConstraints = critical, CA:FALSE\n"
                "keyUsage = critical, digitalSignature\nextendedKeyUsage = serverAuth\n"
                "subjectKeyIdentifier = hash\nauthorityKeyIdentifier = keyid\n"
                "subjectAltName = @alt\n[alt]\n" + "\n".join(alt) + "\n",
                encoding="utf-8",
            )
            _openssl(
                "req", "-new", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:prime256v1",
                "-nodes", "-keyout", "server.key", "-out", "server.csr", "-config", "leaf.cnf",
                cwd=work,
            )  # fmt: skip
            _openssl(
                "x509", "-req", "-in", "server.csr", "-CA", str(ca_cert()), "-CAkey",
                str(ca_key()), "-set_serial", f"0x{secrets.token_hex(16)}", "-days",
                str(CERT_DAYS), "-extfile", "leaf.cnf", "-extensions", "v3_leaf", "-out",
                "server.crt", cwd=work,
            )  # fmt: skip
            # the key first: a reader that sees the new certificate must also find its key
            _private(work / "server.key")
            os.replace(work / "server.key", server_key())
            _private(server_key())
            os.replace(work / "server.crt", server_cert())
        _addresses_file().write_text(json.dumps(names), encoding="utf-8")
        reload_live()
        log.info("tls: certificate issued for %s", ", ".join(everything))


def _is_ip(name: str) -> bool:
    try:
        ipaddress.ip_address(name)
    except ValueError:
        return False
    return True


def expires() -> dt.datetime | None:
    if not server_cert().is_file():
        return None
    try:
        text = _openssl("x509", "-noout", "-enddate", "-in", str(server_cert()), cwd=tls_dir())
    except TlsError:
        return None
    stamp = text.strip().split("=", 1)[-1]  # notAfter=Nov  4 20:00:00 2027 GMT
    try:
        return dt.datetime.strptime(stamp, "%b %d %H:%M:%S %Y %Z").replace(tzinfo=dt.UTC)
    except ValueError:
        return None


def ensure_server_cert() -> None:
    """At start-up: a CA, and a current certificate for the saved addresses."""
    ends = expires()
    soon = dt.datetime.now(dt.UTC) + dt.timedelta(days=RENEW_DAYS)
    if not server_key().is_file() or ends is None or ends < soon:
        issue()


def ca_fingerprint() -> str | None:
    """SHA-256 of the CA certificate, as Android shows it (AB:CD:...)."""
    try:
        der = ssl.PEM_cert_to_DER_cert(ca_cert().read_text(encoding="ascii"))
    except (OSError, ValueError):
        return None
    digest = hashlib.sha256(der).hexdigest().upper()
    return ":".join(digest[i : i + 2] for i in range(0, len(digest), 2))


def server_names() -> list[str]:
    """The names in the current certificate (what the phone may use without a warning)."""
    return clean_addresses([*addresses(), *ALWAYS], enforce_limit=False)


# --------------------------------------------------------------------------- listeners


def reload_live() -> None:
    for ctx in live_contexts:
        try:
            ctx.load_cert_chain(server_cert(), server_key())
        except (OSError, ssl.SSLError) as exc:
            log.error("tls: could not reload the certificate: %s", exc)


def ca_has_name_constraints() -> bool:
    """True when no CA exists yet or the existing CA carries Name Constraints."""
    if not ca_cert().is_file() or not available():
        return True
    try:
        text = _openssl("x509", "-noout", "-text", "-in", str(ca_cert()), cwd=tls_dir())
    except TlsError:
        return True
    return "name constraints" in text.lower()


def status() -> dict[str, Any]:
    ends = expires()
    warning = (
        None
        if ca_has_name_constraints()
        else (
            "Existing private CA lacks Name Constraints; "
            "regenerate /data/tls/ca.* to restrict scope."
        )
    )
    return {
        "enabled": bool(settings.https_listen_port) and server_cert().is_file(),
        "port": settings.https_public_port or settings.https_listen_port,
        "addresses": addresses(),
        "names": server_names(),
        "expires": ends.isoformat() if ends else None,
        "fingerprint": ca_fingerprint(),
        "openssl": available(),
        "ca_warning": warning,
    }
