"""Where the pictures are: the saved library location, shared by the API, worker and keeper.

The wanted location is a small JSON file on the data volume (``/data/library.json``) and the
share password sits next to it in ``/data/library.secret`` (mode 0600, never sent back to the
browser). Files rather than database rows because the mount keeper (:mod:`app.mountd`) runs
as root before and beside the API, and both containers - each with its own mount namespace
and its own keeper - must follow the same settings.

Kinds:
  smb     a Windows/Samba share, mounted by the keeper   (host, share, version, username)
  nfs     an NFS export, mounted by the keeper           (host, export, version)
  folder  a folder on the server, bind-mounted from /host (folder, relative to /host)
  docker  whatever Docker mounted at /library; the keeper only watches it

Everything here is plain Python (no database) so the keeper can import it cheaply.
"""

from __future__ import annotations

import json
import os
import re
import socket
import threading
import time
from pathlib import Path, PurePosixPath
from typing import Any

from .settings import settings

KINDS = ("smb", "nfs", "folder", "docker")
SMB_VERSIONS = ("2.0", "2.1", "3.0", "3.02", "3.1.1")
NFS_VERSIONS = ("3", "4", "4.0", "4.1", "4.2")
MODES = ("ro", "rw")
HOST_ROOT = Path("/host")  # where compose binds the server's own disks for "folder"

_HOST = re.compile(r"^[A-Za-z0-9][A-Za-z0-9.\-]{0,252}$|^\[?[0-9A-Fa-f:]+\]?$")
_CONTROL = re.compile(r"[\x00-\x1f\x7f]")
_USER = re.compile(r"^[^,=\x00-\x1f\x7f]{1,256}$")

# The keeper writes its status at least this often; an older file means it is gone.
STATUS_STALE_SECONDS = 60


class ConfigError(ValueError):
    """The location is not valid; the message is shown to the user as is."""


# --------------------------------------------------------------------------- paths


def config_file() -> Path:
    return settings.data_path / "library.json"


def secret_file() -> Path:
    return settings.data_path / "library.secret"


def run_dir() -> Path:
    return settings.mountd_run_dir


def socket_path() -> Path:
    return run_dir() / "mountd.sock"


def status_file() -> Path:
    return run_dir() / "library-status.json"


# --------------------------------------------------------------------------- validation


def _text(value: Any, field: str, *, required: bool = True, limit: int = 1024) -> str:
    text = "" if value is None else str(value).strip()
    if required and not text:
        raise ConfigError(f"{field} is required")
    if len(text) > limit or _CONTROL.search(text):
        raise ConfigError(f"{field} contains characters that are not allowed")
    return text


def _parts(value: str, field: str) -> list[str]:
    parts = [p for p in value.replace("\\", "/").split("/") if p]
    if any(p in (".", "..") for p in parts):
        raise ConfigError(f"{field} cannot contain . or .. folders")
    return parts


def validate(data: dict[str, Any]) -> dict[str, Any]:
    """A clean location from what the setup form sent, or ConfigError."""
    kind = str(data.get("kind") or "").strip().lower()
    if kind not in KINDS:
        raise ConfigError("choose where the pictures are: an SMB share, NFS, a folder or Docker")
    mode = str(data.get("mode") or "ro")
    if mode not in MODES:
        raise ConfigError("mode must be ro (read-only) or rw")
    cfg: dict[str, Any] = {"kind": kind, "mode": mode}

    if kind in ("smb", "nfs"):
        host = _text(data.get("host"), "NAS address", limit=255)
        for prefix in ("smb://", "nfs://", "\\\\", "//"):
            host = host.removeprefix(prefix)
        host = host.strip("/\\")
        if not _HOST.match(host):
            raise ConfigError("NAS address must be a host name or an IP address")
        cfg["host"] = host

    if kind == "smb":
        parts = _parts(_text(data.get("share"), "share"), "share")
        if not parts:
            raise ConfigError("share is required")
        cfg["share"] = "/".join(parts)
        version = str(data.get("version") or "3.0")
        if version not in SMB_VERSIONS:
            raise ConfigError(f"SMB version must be one of {', '.join(SMB_VERSIONS)}")
        cfg["version"] = version
        user = _text(data.get("username"), "user name", required=False, limit=256)
        if user and not _USER.match(user):
            raise ConfigError("the user name cannot contain , or =")
        cfg["username"] = user
    elif kind == "nfs":
        parts = _parts(_text(data.get("export"), "export path"), "export path")
        if not parts:
            raise ConfigError("export path is required")
        cfg["export"] = "/" + "/".join(parts)
        version = str(data.get("version") or "4.1")
        if version not in NFS_VERSIONS:
            raise ConfigError(f"NFS version must be one of {', '.join(NFS_VERSIONS)}")
        cfg["version"] = version
    elif kind == "folder":
        raw = _text(data.get("folder"), "folder", required=False)
        raw = raw.replace("\\", "/")
        root = HOST_ROOT.as_posix()
        if raw == root or raw.startswith(root + "/"):
            raw = raw[len(root) :]
        cfg["folder"] = "/".join(_parts(raw, "folder"))
    return cfg


def check_password(password: str | None) -> str:
    text = password or ""
    if len(text) > 1024 or re.search(r"[\r\n\x00]", text):
        raise ConfigError("the password cannot contain line breaks")
    return text


def describe(cfg: dict[str, Any] | None) -> str:
    """A human-readable address for the location (never the password)."""
    if not cfg:
        return ""
    kind = cfg.get("kind")
    if kind == "smb":
        return f"smb://{cfg['host']}/{cfg['share']}"
    if kind == "nfs":
        return f"nfs://{cfg['host']}{cfg['export']}"
    if kind == "folder":
        return str(PurePosixPath(HOST_ROOT.as_posix(), cfg.get("folder") or ""))
    return f"{settings.library_path} (mounted by Docker)"


def public(cfg: dict[str, Any] | None) -> dict[str, Any] | None:
    """The location for the settings page: every field but the password, plus a flag."""
    if not cfg:
        return None
    return {**cfg, "url": describe(cfg), "has_password": bool(load_password())}


# --------------------------------------------------------------------------- storage


def _write_private(path: Path, text: str, mode: int) -> None:
    """Write atomically, readable only as ``mode`` allows (no window with looser rights)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, mode)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.chmod(tmp, mode)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def load() -> dict[str, Any] | None:
    """The saved location, or None before setup (or when the file is unreadable)."""
    try:
        data = json.loads(config_file().read_text(encoding="utf-8"))
        return validate(data)
    except (OSError, ValueError):
        return None


def stamp() -> tuple[float, int] | None:
    """Changes whenever the saved location or password changes (keeper polls this)."""
    try:
        a = config_file().stat()
    except OSError:
        return None
    try:
        b = secret_file().stat()
    except OSError:
        return (a.st_mtime, a.st_size)
    return (a.st_mtime + b.st_mtime, a.st_size + b.st_size)


def load_password() -> str:
    try:
        return secret_file().read_text(encoding="utf-8")
    except OSError:
        return ""


def reusable_password(cfg: dict[str, Any]) -> str:
    """Return the stored SMB password only when host and username match the saved location."""
    if cfg.get("kind") != "smb":
        return ""
    saved = load()
    if (
        saved
        and saved.get("kind") == "smb"
        and str(saved.get("host") or "").lower() == str(cfg.get("host") or "").lower()
        and str(saved.get("username") or "") == str(cfg.get("username") or "")
    ):
        return load_password()
    return ""


def save(cfg: dict[str, Any], password: str | None = None) -> dict[str, Any]:
    """Store a location. ``password=None`` keeps the stored one only for the same SMB host/user."""
    clean = validate(cfg)
    if password is not None:
        _write_private(secret_file(), check_password(password), 0o600)
    elif clean["kind"] != "smb" or not reusable_password(clean):
        secret_file().unlink(missing_ok=True)
    _write_private(config_file(), json.dumps(clean, indent=2), 0o600)
    return clean


def seed_from_env(env: dict[str, str] | None = None) -> tuple[dict[str, Any], str] | None:
    """A first location from the old .env settings (NAS_HOST, SMB_SHARE, ...), if any.

    Lets an install that used Docker's CIFS/NFS volume switch to the keeper without retyping
    anything: the same share, user and password.
    """
    env = dict(os.environ if env is None else env)
    host = env.get("NAS_HOST", "").strip()
    mode = env.get("LIBRARY_MODE", "ro").strip() or "ro"
    try:
        if host and env.get("SMB_SHARE", "").strip():
            cfg = validate(
                {
                    "kind": "smb",
                    "host": host,
                    "share": env["SMB_SHARE"],
                    "version": env.get("SMB_VERSION") or "3.0",
                    "username": env.get("SMB_USERNAME", ""),
                    "mode": mode,
                }
            )
            return cfg, check_password(env.get("SMB_PASSWORD", ""))
        if host and env.get("NFS_EXPORT", "").strip():
            cfg = validate(
                {
                    "kind": "nfs",
                    "host": host,
                    "export": env["NFS_EXPORT"],
                    "version": env.get("NFS_VERSION") or "4.1",
                    "mode": mode,
                }
            )
            return cfg, ""
    except ConfigError:
        return None
    return None


# --------------------------------------------------------------------------- the keeper


def managed() -> bool:
    """True when a mount keeper runs in this container (it needs CAP_SYS_ADMIN)."""
    return socket_path().exists()


def read_status() -> dict[str, Any] | None:
    """The keeper's last status, or None when there is no keeper or it stopped writing."""
    try:
        path = status_file()
        age = time.time() - path.stat().st_mtime
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if age > STATUS_STALE_SECONDS:
        return None
    return data


class KeeperUnavailable(RuntimeError):
    pass


def call(op: str, timeout: float = 30.0, **payload: Any) -> dict[str, Any]:
    """One request to this container's keeper over its unix socket."""
    if not managed():
        raise KeeperUnavailable(
            "this container cannot mount shares itself (it needs the SYS_ADMIN capability; "
            "see docs/DOCKER_SETUP.md)"
        )
    message = json.dumps({"op": op, **payload}).encode() + b"\n"
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.settimeout(timeout)
            sock.connect(str(socket_path()))
            sock.sendall(message)
            chunks = []
            while True:
                chunk = sock.recv(65536)
                if not chunk:
                    break
                chunks.append(chunk)
                if chunk.endswith(b"\n"):
                    break
    except OSError as exc:
        raise KeeperUnavailable(f"the mount keeper did not answer: {exc}") from exc
    try:
        return json.loads(b"".join(chunks).decode())
    except ValueError as exc:
        raise KeeperUnavailable("the mount keeper sent an unreadable answer") from exc
