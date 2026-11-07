"""Settings -> Phone app: the HTTPS address, the board's certificate, and the addresses in it."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .. import tls

router = APIRouter(tags=["phone app"])


class AddressesInput(BaseModel):
    addresses: list[str] = Field(default_factory=list, max_length=tls.MAX_ADDRESSES)


@router.get("/api/phone")
def phone_status() -> dict[str, Any]:
    """Whether HTTPS runs, on which port, for which addresses, and the CA fingerprint."""
    return tls.status()


@router.put("/api/phone/addresses")
def set_addresses(body: AddressesInput) -> dict[str, Any]:
    """The addresses the phone uses; issues a certificate for them (live, no restart)."""
    try:
        tls.issue(tls.clean_addresses(body.addresses))
    except tls.TlsError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return tls.status()


@router.get("/api/phone/ca.crt")
def download_ca() -> FileResponse:
    """The board's CA certificate, to install on the phone (public: it holds no secret)."""
    try:
        tls.ensure_ca()
    except tls.TlsError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return FileResponse(
        tls.ca_cert(),
        media_type="application/x-x509-ca-cert",
        filename="artwork-board-ca.crt",
    )
