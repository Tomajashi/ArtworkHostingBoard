"""HTTPS for the phone app: the board's own certificate authority and server certificate."""

from __future__ import annotations

import datetime as dt
import shutil
import socket
import ssl
import threading

import pytest

from app import tls

needs_openssl = pytest.mark.skipif(not tls.available(), reason="openssl command not installed")


@pytest.fixture(autouse=True)
def fresh_tls():
    shutil.rmtree(tls.tls_dir(), ignore_errors=True)
    tls.live_contexts.clear()
    yield
    shutil.rmtree(tls.tls_dir(), ignore_errors=True)
    tls.live_contexts.clear()


def handshake(server_ctx: ssl.SSLContext, hostname: str) -> None:
    """Connect to a one-shot TLS server on 127.0.0.1 as ``hostname``, trusting only the CA."""
    listener = socket.create_server(("127.0.0.1", 0))
    port = listener.getsockname()[1]

    def accept() -> None:
        conn, _ = listener.accept()
        try:
            with server_ctx.wrap_socket(conn, server_side=True) as tls_conn:
                tls_conn.recv(1)
        except (ssl.SSLError, OSError):
            pass
        finally:
            listener.close()

    thread = threading.Thread(target=accept, daemon=True)
    thread.start()
    client = ssl.create_default_context(cafile=str(tls.ca_cert()))
    try:
        with (
            socket.create_connection(("127.0.0.1", port), timeout=10) as raw,
            client.wrap_socket(raw, server_hostname=hostname) as conn,
        ):
            conn.sendall(b"x")
    finally:
        thread.join(timeout=10)


def server_context() -> ssl.SSLContext:
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(tls.server_cert(), tls.server_key())
    return ctx


def test_addresses_are_cleaned_up():
    assert tls.clean_addresses(
        ["https://192.168.1.20:8443/", "TrueNAS.local", "[fe80::1]:8443", "192.168.1.20", " "]
    ) == ["192.168.1.20", "truenas.local", "fe80::1"]


@pytest.mark.parametrize("bad", ["bad host!", "nas;rm -rf", "a" * 300, "*.local"])
def test_things_that_are_not_addresses_are_refused(bad):
    with pytest.raises(tls.TlsError):
        tls.clean_addresses([bad])


def test_at_most_eight_addresses():
    assert len(tls.clean_addresses([f"10.0.0.{i}" for i in range(8)])) == 8
    with pytest.raises(tls.TlsError):
        tls.clean_addresses([f"10.0.0.{i}" for i in range(9)])


@needs_openssl
def test_eight_user_addresses_succeed_with_always_appended(client):
    addrs = [f"10.0.0.{i + 1}" for i in range(8)]
    r = client.put("/api/phone/addresses", json={"addresses": addrs})
    assert r.status_code == 200
    assert client.get("/api/phone").status_code == 200
    assert "localhost" in tls.server_names()


@needs_openssl
def test_the_certificate_is_trusted_for_the_phone_addresses_and_nothing_else():
    tls.issue(["192.168.1.20", "nas.local"])
    assert tls.addresses() == ["192.168.1.20", "nas.local"]
    assert set(tls.server_names()) == {"192.168.1.20", "nas.local", "localhost", "127.0.0.1"}
    ctx = server_context()
    handshake(ctx, "nas.local")
    handshake(ctx, "192.168.1.20")
    handshake(ctx, "localhost")
    with pytest.raises(ssl.SSLCertVerificationError):
        handshake(ctx, "other.local")
    left = tls.expires() - dt.datetime.now(dt.UTC)
    assert dt.timedelta(days=390) < left <= dt.timedelta(days=tls.CERT_DAYS)
    fingerprint = tls.ca_fingerprint()
    assert fingerprint and len(fingerprint.split(":")) == 32


@needs_openssl
def test_new_addresses_reload_a_running_listener_and_keep_the_ca():
    tls.issue(["nas.local"])
    fingerprint = tls.ca_fingerprint()
    live = server_context()
    tls.live_contexts.append(live)
    with pytest.raises(ssl.SSLCertVerificationError):
        handshake(live, "board.home")
    tls.issue(["board.home"])
    handshake(live, "board.home")  # same context object, new certificate
    assert tls.ca_fingerprint() == fingerprint  # the phone keeps trusting the same CA


@needs_openssl
def test_a_certificate_close_to_expiring_is_renewed(monkeypatch):
    tls.issue(["nas.local"])
    issued = []
    monkeypatch.setattr(tls, "expires", lambda: dt.datetime.now(dt.UTC) + dt.timedelta(days=3))
    monkeypatch.setattr(tls, "issue", lambda names=None: issued.append(names))
    tls.ensure_server_cert()
    assert issued == [None]


@needs_openssl
def test_phone_api(client):
    assert client.put("/api/phone/addresses", json={"addresses": ["bad host!"]}).status_code == 422
    body = client.put("/api/phone/addresses", json={"addresses": ["192.168.1.20"]}).json()
    assert body["addresses"] == ["192.168.1.20"] and "192.168.1.20" in body["names"]
    assert body["enabled"] is True and body["port"] == 8443 and body["fingerprint"]
    response = client.get("/api/phone/ca.crt")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/x-x509-ca-cert")
    assert response.text.startswith("-----BEGIN CERTIFICATE-----")
    assert "PRIVATE KEY" not in response.text


def test_the_certificate_download_needs_no_sign_in():
    from app.api.deps import needs_auth

    assert not needs_auth("/api/phone/ca.crt")
    assert needs_auth("/api/phone")


@needs_openssl
def test_private_ca_has_pathlen_zero_and_name_constraints(tmp_path):
    tls.issue(["nas.local", "192.168.1.20"])
    text = tls._openssl("x509", "-noout", "-text", "-in", str(tls.ca_cert()), cwd=tls.tls_dir())
    assert "CA:TRUE, pathlen:0" in text
    assert "Name Constraints: critical" in text
    assert tls.ca_has_name_constraints() is True
    assert tls.status()["ca_warning"] is None

    # A public domain signed by this constrained CA must be rejected by TLS verification.
    cnf = tmp_path / "public.cnf"
    cnf.write_text(
        "[req]\ndistinguished_name = dn\nprompt = no\n[dn]\nCN = example.com\n"
        "[ext]\nbasicConstraints = critical, CA:FALSE\nkeyUsage = critical, digitalSignature\n"
        "extendedKeyUsage = serverAuth\nsubjectAltName = DNS:example.com\n",
        encoding="utf-8",
    )
    tls._openssl(
        "req", "-new", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:prime256v1",
        "-nodes", "-keyout", "pub.key", "-out", "pub.csr", "-config", str(cnf),
        cwd=tmp_path,
    )  # fmt: skip
    tls._openssl(
        "x509", "-req", "-in", "pub.csr", "-CA", str(tls.ca_cert()), "-CAkey",
        str(tls.ca_key()), "-set_serial", "0x99", "-days", "30", "-extfile", str(cnf),
        "-extensions", "ext", "-out", "pub.crt", cwd=tmp_path,
    )  # fmt: skip
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(tmp_path / "pub.crt", tmp_path / "pub.key")
    with pytest.raises(ssl.SSLCertVerificationError):
        handshake(ctx, "example.com")


@needs_openssl
def test_legacy_ca_without_name_constraints_surfaces_warning(tmp_path):
    tls.tls_dir().mkdir(parents=True, exist_ok=True)
    cnf = tmp_path / "legacy-ca.cnf"
    cnf.write_text(
        "[req]\ndistinguished_name = dn\nprompt = no\n[dn]\nCN = Legacy CA\n"
        "[v3_ca]\nbasicConstraints = critical, CA:TRUE\nkeyUsage = critical, keyCertSign\n",
        encoding="utf-8",
    )
    tls._openssl(
        "req", "-x509", "-new", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:prime256v1",
        "-nodes", "-keyout", str(tls.ca_key()), "-out", str(tls.ca_cert()), "-days", "30",
        "-config", str(cnf), "-extensions", "v3_ca", cwd=tmp_path,
    )  # fmt: skip
    assert tls.ca_has_name_constraints() is False
    assert tls.status()["ca_warning"] is not None
