"""The mount keeper: keeps the library mounted at /library from inside the container.

Docker used to mount the NAS share itself (a CIFS or NFS volume). That ties the board to the
NAS: when the share cannot be mounted at the moment the container is created, Docker does not
start the container at all, and settings cannot even be opened. With the keeper the containers
always start. It runs as root (``docker-entrypoint.sh`` starts it when the container has
CAP_SYS_ADMIN), mounts the saved location in the background, checks it every 20 seconds and
mounts again once the NAS is back. The API and the worker run as the unprivileged ``artwork``
user and only read its status, or ask it over a unix socket to test or apply a location.

Each container has its own mount namespace, so the app and the worker each run a keeper; both
follow the same saved location (see :mod:`app.library_config`).

Run: ``python -m app.mountd`` (as root).
"""

from __future__ import annotations

import contextlib
import datetime as dt
import json
import logging
import os
import shutil
import socketserver
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

from . import library_config as lc
from .settings import settings

log = logging.getLogger("mountd")

TICK_SECONDS = 5  # how often the saved location is re-read
PROBE_EVERY_SECONDS = 20  # how often a mounted share is checked
PROBE_TIMEOUT_SECONDS = 5  # a share that takes longer to list counts as gone
MOUNT_TIMEOUT_SECONDS = 30
BACKOFF_SECONDS = (20, 40, 80, 120)  # retry delays while the NAS is away


def _now() -> str:
    return dt.datetime.now(dt.UTC).isoformat(timespec="seconds")


def _ids() -> tuple[int, int]:
    return int(os.environ.get("PUID", "568")), int(os.environ.get("PGID", "568"))


# --------------------------------------------------------------------------- mount table


def _unescape(field: str) -> str:
    return (
        field.replace("\\040", " ")
        .replace("\\011", "\t")
        .replace("\\012", "\n")
        .replace("\\134", "\\")
    )


def mounts_at(target: Path) -> list[tuple[str, str]]:
    """(fstype, source) of every mount stacked on ``target``, oldest first."""
    found = []
    try:
        lines = Path("/proc/self/mountinfo").read_text(encoding="utf-8").splitlines()
    except OSError:
        return found
    for line in lines:
        left, _, right = line.partition(" - ")
        fields = left.split()
        if len(fields) < 5 or _unescape(fields[4]) != str(target):
            continue
        rest = right.split()
        found.append((rest[0] if rest else "", rest[1] if len(rest) > 1 else ""))
    return found


# --------------------------------------------------------------------------- commands


def _run(args: list[str], timeout: float) -> tuple[int, str]:
    try:
        done = subprocess.run(args, capture_output=True, text=True, timeout=timeout, check=False)
    except subprocess.TimeoutExpired:
        return 124, "timed out"
    except OSError as exc:
        return 127, str(exc)
    return done.returncode, (done.stderr or done.stdout or "").strip()


def probe(path: Path) -> tuple[bool, bool, str | None]:
    """(answers, has_entries, error): list one entry of ``path`` within a few seconds.

    Runs in a child process so a share that hangs cannot hang the keeper.
    """
    try:
        done = subprocess.run(
            ["find", str(path), "-mindepth", "1", "-maxdepth", "1", "-print", "-quit"],
            capture_output=True,
            text=True,
            timeout=PROBE_TIMEOUT_SECONDS,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return False, False, "the share stopped answering"
    except OSError as exc:
        return False, False, str(exc)
    if done.returncode != 0:
        return False, False, (done.stderr or "cannot list the folder").strip().splitlines()[-1]
    return True, bool(done.stdout.strip()), None


def sample(path: Path, limit: int = 12) -> tuple[list[str], int]:
    """Up to ``limit`` names in ``path`` and how many entries it has (counted to 1000)."""
    names: list[str] = []
    count = 0
    with contextlib.suppress(OSError), os.scandir(path) as entries:
        for entry in entries:
            count += 1
            if len(names) < limit and not entry.name.startswith("."):
                names.append(entry.name + ("/" if entry.is_dir(follow_symlinks=False) else ""))
            if count >= 1000:
                break
    return sorted(names, key=str.lower), count


def friendly(cfg: dict[str, Any], message: str) -> str:
    """A mount error in words a person can act on."""
    text = message.lower()
    kind, host = cfg.get("kind"), cfg.get("host", "")
    if "capability set" in text:
        return (
            "mount.cifs needs the DAC_READ_SEARCH capability as well as SYS_ADMIN; add both "
            "under cap_add (see docker-compose.managed.yml)"
        )
    if "could not resolve" in text or "resolve address" in text or "name or service" in text:
        return f"can't find a machine called {host}; check the NAS address"
    if any(
        hint in text
        for hint in (
            "error(112)",
            "error(113)",
            "error(110)",
            "error(111)",
            "host is down",
            "no route",
            "timed out",
            "connection refused",
            "unreachable",
        )
    ):
        return f"can't reach {host}: is the NAS on, and is the address right?"
    if "error(13)" in text or "permission denied" in text or "access denied" in text:
        if kind == "smb":
            return "the NAS refused the user name or password, or this user can't open the share"
        if kind == "nfs":
            return (
                "the NAS refused this machine: allow this server's IP address in the NFS "
                "share's settings"
            )
        return (
            "the server's security profile blocks mounting; give the container "
            "security_opt apparmor:unconfined (see docs/DOCKER_SETUP.md)"
        )
    if "error(2)" in text or "no such file" in text or "not found" in text:
        what = "share" if kind == "smb" else "export" if kind == "nfs" else "folder"
        return f"the {what} wasn't found" + (f" on {host}" if host else "")
    if "error(95)" in text or "operation not supported" in text or "error(22)" in text:
        return "the NAS didn't accept this SMB version; try another one"
    if "operation not permitted" in text or "error(1)" in text or "must be superuser" in text:
        return "this container isn't allowed to mount shares (it needs the SYS_ADMIN capability)"
    return message.splitlines()[0] if message else "mounting failed"


class Mounter:
    """Mount commands for one location (all values come from library_config.validate)."""

    def __init__(self, cfg: dict[str, Any], password: str) -> None:
        self.cfg = cfg
        self.password = password

    def _cifs_options(self, cred: Path | None) -> str:
        uid, gid = _ids()
        rw = self.cfg["mode"] == "rw"
        options = [
            f"credentials={cred}" if cred else "guest",
            f"vers={self.cfg['version']}",
            self.cfg["mode"],
            f"uid={uid}",
            f"gid={gid}",
            f"file_mode={'0644' if rw else '0444'}",
            f"dir_mode={'0755' if rw else '0555'}",
            "iocharset=utf8",
            "noserverino",
            "actimeo=30",
            "soft",
            "echo_interval=10",
            "nosuid",
            "nodev",
            "noexec",
        ]
        return ",".join(options)

    def _credentials(self, target: Path) -> Path | None:
        user = self.cfg.get("username") or ""
        if not user:
            return None
        domain = ""
        if "\\" in user:
            domain, user = user.split("\\", 1)
        lines = [f"username={user}", f"password={self.password}"]
        if domain:
            lines.append(f"domain={domain}")
        cred = lc.run_dir() / f"smb-{abs(hash(str(target)))}.cred"
        lc._write_private(cred, "\n".join(lines) + "\n", 0o600)
        return cred

    def mount(self, target: Path) -> str | None:
        """Mount onto ``target``; None on success, otherwise a friendly error."""
        kind = self.cfg["kind"]
        target.mkdir(parents=True, exist_ok=True)
        if kind == "smb":
            cred = self._credentials(target)
            try:
                device = f"//{self.cfg['host']}/{self.cfg['share']}"
                args = ["mount", "-t", "cifs", device, str(target), "-o", self._cifs_options(cred)]
                code, out = _run(args, MOUNT_TIMEOUT_SECONDS)
            finally:
                if cred:
                    cred.unlink(missing_ok=True)
        elif kind == "nfs":
            version = self.cfg["version"]
            options = [f"vers={version}", self.cfg["mode"], "soft", "timeo=50", "retrans=2"]
            options += ["nosuid", "nodev", "noexec"] + (["nolock"] if version == "3" else [])
            device = f"{self.cfg['host']}:{self.cfg['export']}"
            args = ["mount", "-t", "nfs", device, str(target), "-o", ",".join(options)]
            code, out = _run(args, MOUNT_TIMEOUT_SECONDS)
        elif kind == "folder":
            source = (lc.HOST_ROOT / self.cfg.get("folder", "")).resolve()
            root = lc.HOST_ROOT.resolve()
            if source != root and root not in source.parents:
                return "that folder is outside the server folders shared with the board"
            if not source.is_dir():
                return f"{source} doesn't exist or isn't a folder"
            code, out = _run(["mount", "--bind", str(source), str(target)], MOUNT_TIMEOUT_SECONDS)
            if code == 0 and self.cfg["mode"] == "ro":
                code, out = _run(["mount", "-o", "remount,bind,ro", str(target)], 10)
                if code != 0:
                    unmount(target)
        else:  # docker: nothing to mount
            return None
        return None if code == 0 else friendly(self.cfg, out)


def unmount(target: Path) -> None:
    _run(["umount", "-l", str(target)], 10)


# --------------------------------------------------------------------------- the keeper


class Keeper:
    """Keeps ``target`` mounted as the saved location says, and reports how that goes."""

    def __init__(self, target: Path | None = None) -> None:
        self.target = target or settings.library_path
        self.base = len(mounts_at(self.target))  # what Docker put there before us
        self.lock = threading.Lock()  # one mount operation at a time
        self.wake = threading.Event()
        self.applied = threading.Condition()
        self.cfg: dict[str, Any] | None = None
        self.cfg_stamp: Any = object()  # never equal: the first step loads the location
        self.generation = 0
        self.rounds = 0
        self.failures = 0
        self.next_try = 0.0
        self.last_probe = 0.0
        self.status: dict[str, Any] = {"state": "connecting", "since": _now()}

    # -- status ---------------------------------------------------------------
    def set(self, state: str, error: str | None = None, **extra: Any) -> None:
        previous = self.status.get("state")
        since = self.status.get("since") if previous == state else _now()
        if previous != state:
            log.info("library %s%s", state, f": {error}" if error else "")
        self.status = {
            "state": state,
            "since": since,
            "checked": _now(),
            "error": error,
            "managed": True,
            "kind": (self.cfg or {}).get("kind"),
            "source": lc.describe(self.cfg),
            "retry_in": max(0, round(self.next_try - time.monotonic())) if error else 0,
            "generation": self.generation,
            **extra,
        }
        self.write_status()

    def write_status(self) -> None:
        with contextlib.suppress(OSError):
            lc._write_private(lc.status_file(), json.dumps(self.status), 0o644)

    def ours(self) -> bool:
        return len(mounts_at(self.target)) > self.base

    def drop(self) -> None:
        while self.ours():
            before = len(mounts_at(self.target))
            unmount(self.target)
            if len(mounts_at(self.target)) >= before:
                log.warning("could not unmount %s", self.target)
                break

    # -- one round -------------------------------------------------------------
    def step(self) -> None:
        with self.lock:
            stamp = lc.stamp()
            if stamp != self.cfg_stamp:
                self.cfg_stamp = stamp
                self.cfg = lc.load()
                self.generation += 1
                self.drop()
                self.failures, self.next_try, self.last_probe = 0, 0.0, 0.0
                self.set("connecting")
            try:
                self._step()
            finally:
                with self.applied:
                    self.rounds += 1
                    self.applied.notify_all()

    def _step(self) -> None:
        now = time.monotonic()
        cfg = self.cfg
        if cfg is None:
            self.set("unconfigured")
            return
        if cfg["kind"] == "docker" or self.ours():
            if now - self.last_probe < PROBE_EVERY_SECONDS and self.status["state"] == "online":
                self.write_status()  # keep the file fresh so readers trust it
                return
            self.last_probe = now
            answers, entries, error = probe(self.target)
            if answers:
                self.failures = 0
                self.set("online", empty=not entries)
                return
            if cfg["kind"] == "docker":
                self.set("offline", error or "the library folder isn't readable")
                return
            log.warning("share stopped answering (%s); unmounting", error)
            self.drop()
            self._backoff()
            self.set("offline", error or "the share stopped answering")
            return
        if now < self.next_try:
            self.write_status()
            return
        error = Mounter(cfg, lc.load_password()).mount(self.target)
        if error:
            self._backoff()
            self.set("offline", error)
            return
        self.last_probe = time.monotonic()
        answers, entries, probe_error = probe(self.target)
        if not answers:
            self.drop()
            self._backoff()
            self.set("offline", probe_error or "the share was mounted but doesn't answer")
            return
        self.failures = 0
        self.set("online", empty=not entries)

    def _backoff(self) -> None:
        self.failures += 1
        delay = BACKOFF_SECONDS[min(self.failures, len(BACKOFF_SECONDS)) - 1]
        self.next_try = time.monotonic() + delay

    # -- requests ----------------------------------------------------------------
    def apply(self, wait: float = 25.0) -> dict[str, Any]:
        """Re-read the saved location now and wait until it is mounted (or failed)."""
        deadline = time.monotonic() + wait
        start_round = self.rounds
        target_stamp = lc.stamp()
        self.wake.set()
        with self.applied:
            while time.monotonic() < deadline:
                if (
                    self.rounds > start_round
                    and self.cfg_stamp == target_stamp
                    and self.status.get("state") != "connecting"
                ):
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self.applied.wait(timeout=min(0.5, remaining))
        return self.status

    def test(self, data: dict[str, Any], password: str | None) -> dict[str, Any]:
        """Try a location without saving it: mount it on a scratch folder and look inside."""
        try:
            cfg = lc.validate(data)
            secret = lc.reusable_password(cfg) if password is None else lc.check_password(password)
        except lc.ConfigError as exc:
            return {"ok": False, "error": str(exc)}
        if cfg["kind"] == "docker":
            answers, _entries, error = probe(settings.library_path)
            names, count = sample(settings.library_path) if answers else ([], 0)
            return {"ok": answers, "error": error, "sample": names, "count": count}
        scratch = lc.run_dir() / f"probe-{os.getpid()}-{threading.get_ident()}"
        scratch.mkdir(parents=True, exist_ok=True)
        base = len(mounts_at(scratch))
        try:
            error = Mounter(cfg, secret).mount(scratch)
            if error:
                return {"ok": False, "error": error}
            answers, _entries, probe_error = probe(scratch)
            if not answers:
                error = probe_error or "mounted, but the share doesn't answer"
                return {"ok": False, "error": error}
            names, count = sample(scratch)
            return {"ok": True, "error": None, "sample": names, "count": count}
        finally:
            while len(mounts_at(scratch)) > base:
                before = len(mounts_at(scratch))
                unmount(scratch)
                if len(mounts_at(scratch)) >= before:
                    log.warning("could not unmount probe %s", scratch)
                    break
            with contextlib.suppress(OSError):
                scratch.rmdir()

    def browse(self, folder: str) -> dict[str, Any]:
        """Sub-folders of a server folder under /host, for the setup folder picker."""
        try:
            rel = lc.validate({"kind": "folder", "folder": folder})["folder"]
        except lc.ConfigError as exc:
            return {"ok": False, "error": str(exc)}
        return _browse_unprivileged(rel)

    # -- loop --------------------------------------------------------------------
    def run_forever(self) -> None:
        while True:
            try:
                self.step()
            except Exception:  # the keeper must outlive any single bad round
                log.exception("mount keeper round failed")
            self.wake.wait(TICK_SECONDS)
            self.wake.clear()


def _browse_unprivileged(rel: str) -> dict[str, Any]:
    """Run ``browse_host`` as PUID:PGID when mountd is root so DAC_READ_SEARCH cannot leak."""
    if not hasattr(os, "fork") or getattr(os, "geteuid", lambda: -1)() != 0:
        return browse_host(rel)
    r_fd, w_fd = os.pipe()
    pid = os.fork()
    if pid == 0:
        try:
            os.close(r_fd)
            uid, gid = _ids()
            os.setgid(gid)
            if hasattr(os, "setgroups"):
                os.setgroups([])
            os.setuid(uid)
            payload = json.dumps(browse_host(rel)).encode("utf-8")
        except Exception as exc:
            payload = json.dumps({"ok": False, "error": str(exc), "folders": []}).encode("utf-8")
        try:
            view = memoryview(payload)
            while view:
                written = os.write(w_fd, view)
                view = view[written:]
        finally:
            os.close(w_fd)
            os._exit(0)
    os.close(w_fd)
    chunks: list[bytes] = []
    total = 0
    try:
        while total < (1 << 20):
            chunk = os.read(r_fd, 65536)
            if not chunk:
                break
            chunks.append(chunk)
            total += len(chunk)
    finally:
        os.close(r_fd)
        os.waitpid(pid, 0)
    try:
        return json.loads(b"".join(chunks).decode("utf-8"))
    except ValueError:
        return {"ok": False, "error": "could not read folder listing", "folders": []}


def browse_host(rel: str) -> dict[str, Any]:
    """Sub-folders of ``/host/<rel>`` (works without root; the API calls it directly)."""
    root = lc.HOST_ROOT
    if not root.is_dir():
        return {"ok": False, "error": "no server folders are shared with the board", "folders": []}
    path = (root / rel).resolve()
    if path != root.resolve() and root.resolve() not in path.parents:
        return {"ok": False, "error": "outside the shared server folders", "folders": []}
    folders: list[str] = []
    try:
        with os.scandir(path) as entries:
            for entry in entries:
                if entry.name.startswith(".") or not entry.is_dir():
                    continue
                folders.append(entry.name)
                if len(folders) >= 500:
                    break
    except OSError as exc:
        return {"ok": False, "error": str(exc), "folders": []}
    return {"ok": True, "error": None, "folder": rel, "folders": sorted(folders, key=str.lower)}


# --------------------------------------------------------------------------- socket


class _Handler(socketserver.StreamRequestHandler):
    keeper: Keeper
    timeout = 10.0

    def handle(self) -> None:
        try:
            raw = self.rfile.readline(1 << 20)
        except OSError:
            return
        try:
            request = json.loads(raw or b"{}")
        except ValueError:
            request = {}
        op = request.get("op")
        if op == "status":
            answer = self.keeper.status
        elif op == "apply":
            answer = self.keeper.apply()
        elif op == "test":
            answer = self.keeper.test(request.get("config") or {}, request.get("password"))
        elif op == "browse":
            answer = self.keeper.browse(str(request.get("folder") or ""))
        else:
            answer = {"ok": False, "error": f"unknown request {op!r}"}
        self.wfile.write(json.dumps(answer).encode() + b"\n")


def serve(keeper: Keeper) -> socketserver.BaseServer:
    # defined here: UnixStreamServer only exists on Linux (the tests also run on Windows)
    class Server(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
        daemon_threads = True

    path = lc.socket_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    handler = type("Handler", (_Handler,), {"keeper": keeper})
    old_umask = os.umask(0o117)
    try:
        server = Server(str(path), handler)
    finally:
        os.umask(old_umask)
    _uid, gid = _ids()
    with contextlib.suppress(OSError):
        os.chown(path, 0, gid)
    os.chmod(path, 0o660)
    threading.Thread(target=server.serve_forever, name="mountd-socket", daemon=True).start()
    return server


def seed(target: Path) -> None:
    """Before the first setup: carry over the old .env share, or what Docker mounted."""
    if lc.config_file().exists():
        return
    uid, gid = _ids()
    on_target = mounts_at(target)
    seeded = lc.seed_from_env()
    if on_target and on_target[-1][0] in ("cifs", "smb3", "nfs", "nfs4"):
        # Docker already mounts the share here (old compose overlay): just watch it
        lc.save({"kind": "docker"})
        log.info("library: Docker mounts %s here; watching it", on_target[-1][1])
    elif seeded:
        cfg, password = seeded
        lc.save(cfg, password if cfg["kind"] == "smb" else None)
        log.info("library: carried over %s from the environment", lc.describe(cfg))
    else:
        return
    for path in (lc.config_file(), lc.secret_file()):
        with contextlib.suppress(OSError):
            os.chown(path, uid, gid)


def main() -> None:
    logging.basicConfig(
        level=getattr(logging, os.environ.get("LOG_LEVEL", "INFO").upper(), logging.INFO),
        format="%(asctime)s %(levelname)s mountd: %(message)s",
    )
    if os.geteuid() != 0:
        log.error("the mount keeper must run as root; not started")
        return
    for tool in ("mount", "umount", "find"):
        if shutil.which(tool) is None:
            log.error("%s is missing from the image; not started", tool)
            return
    run = lc.run_dir()
    run.mkdir(parents=True, exist_ok=True)
    _uid, gid = _ids()
    with contextlib.suppress(OSError):
        os.chown(run, 0, gid)
    os.chmod(run, 0o750)
    keeper = Keeper()
    seed(keeper.target)
    serve(keeper)
    log.info("watching %s", keeper.target)
    keeper.run_forever()


if __name__ == "__main__":
    main()
