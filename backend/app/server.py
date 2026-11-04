"""``board serve``: the web app over plain HTTP and, for the phone app, over HTTPS too.

One process, one app, two listeners: port 8000 as before (the PC, old bookmarks, the
healthcheck) and ``HTTPS_LISTEN_PORT`` (default 8443) with the board's own certificate (see
:mod:`app.tls`), which Android needs before it installs the web app. Only the first listener
runs the app's start-up (migrations, background tasks). Without ``openssl`` or with
``HTTPS_LISTEN_PORT=0`` the board serves plain HTTP alone, exactly as before.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import signal
import ssl

import uvicorn

from . import tls
from .settings import settings

log = logging.getLogger(__name__)

RENEW_CHECK_SECONDS = 24 * 3600


class _Server(uvicorn.Server):
    """A uvicorn server that leaves stop signals to :func:`_run`, which stops both."""

    @contextlib.contextmanager
    def capture_signals(self):  # type: ignore[override]
        yield


def _https_config(host: str, port: int) -> uvicorn.Config | None:
    try:
        tls.ensure_server_cert()
        config = uvicorn.Config(
            "app.main:app",
            host=host,
            port=port,
            lifespan="off",  # the HTTP listener already runs start-up and shutdown
            ssl_certfile=str(tls.server_cert()),
            ssl_keyfile=str(tls.server_key()),
        )
        config.load()
    except (tls.TlsError, OSError, ssl.SSLError) as exc:
        log.error("HTTPS for the phone app is off: %s", exc)
        return None
    if config.ssl is not None:
        tls.live_contexts.append(config.ssl)  # a new certificate reloads it in place
    return config


async def _renew_daily() -> None:
    while True:
        await asyncio.sleep(RENEW_CHECK_SECONDS)
        try:
            await asyncio.to_thread(tls.ensure_server_cert)
        except tls.TlsError as exc:
            log.error("tls: renewing the certificate failed: %s", exc)


async def _run(servers: list[uvicorn.Server]) -> None:
    loop = asyncio.get_running_loop()

    def stop(*_args) -> None:
        for server in servers:
            server.should_exit = True

    for sig in (signal.SIGTERM, signal.SIGINT):
        with contextlib.suppress(NotImplementedError, RuntimeError, ValueError):
            loop.add_signal_handler(sig, stop)
    renew = asyncio.create_task(_renew_daily()) if len(servers) > 1 else None
    try:
        await asyncio.gather(*(server.serve() for server in servers))
    finally:
        if renew is not None:
            renew.cancel()


def serve(host: str = "0.0.0.0", port: int = 8000, https_port: int | None = None) -> None:
    https_port = settings.https_listen_port if https_port is None else https_port
    servers: list[uvicorn.Server] = [_Server(uvicorn.Config("app.main:app", host=host, port=port))]
    if https_port:
        config = _https_config(host, https_port)
        if config is not None:
            servers.append(_Server(config))
            log.info("phone app: HTTPS on port %d", https_port)
    asyncio.run(_run(servers))
