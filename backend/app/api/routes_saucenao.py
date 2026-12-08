"""Reverse image search on SauceNAO: status, consent, one image, or a whole selection.

Every search uploads the image's grid thumbnail to saucenao.com, so the feature is off
until switched on in Settings, searching one image needs the user's recorded consent, and
a selection is only queued when the request confirms it.
"""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from ..db import SessionLocal, get_session
from ..pipeline import saucenao
from ..pipeline.saucenao import SauceNaoError
from ..settings import settings
from ..tasks.handlers import StageError
from .routes_library import get_image_or_404

router = APIRouter(tags=["saucenao"])
Db = Annotated[Session, Depends(get_session)]

# SauceNaoError.kind -> HTTP status
STATUS_FOR = {
    "disabled": 409,
    "no_key": 409,
    "consent": 409,
    "not_allowed": 403,
    "cooling_down": 429,
    "rate_limited": 429,
    "daily_limit": 429,
    "blocked": 503,
    "bad_key": 502,
    "bad_image": 422,
    "unavailable": 502,
}


def error_response(exc: SauceNaoError) -> JSONResponse:
    headers = {"Retry-After": str(exc.retry_after)} if exc.retry_after else None
    return JSONResponse(
        status_code=STATUS_FOR.get(exc.kind, 502),
        content={"detail": exc.message, "kind": exc.kind, "retry_after": exc.retry_after},
        headers=headers,
    )


@router.get("/api/saucenao/status")
def status(session: Db) -> dict[str, Any]:
    """What the UI needs to offer a search. Never includes the key itself."""
    return {
        "enabled": settings.saucenao_enabled,
        "key_configured": bool(settings.saucenao_api_key.strip()),
        "consented_at": saucenao.consented_at(session),
        "max_rating": settings.saucenao_max_rating,
        "min_similarity": settings.saucenao_min_similarity,
        "upload_size": settings.thumb_size,
        "quota": saucenao.last_quota(session),
        "cooldown": saucenao.cooldown(session),
        "queued": len(saucenao.queued_ids(session)),
    }


class SelectionInput(BaseModel):
    image_ids: list[int] = Field(default_factory=list, max_length=5000)
    refresh: bool = Field(False, description="also search pictures searched before")
    confirm: bool = Field(False, description="false: only report what would be sent")


@router.post("/api/bulk/saucenao")
def search_selection(session: Db, payload: SelectionInput):
    """Queue a search for each picture of a grid selection, or (confirm=false) preview it.

    The answer says how many pictures would be / were sent, why the rest are skipped, and
    roughly how long the queue takes at SauceNAO's 30-second limit.
    """
    try:
        saucenao.check_enabled()
    except SauceNaoError as exc:
        return error_response(exc)
    plan = saucenao.plan_selection(session, payload.image_ids, refresh=payload.refresh)
    send = plan.pop("send")
    queued = 0
    if payload.confirm and send:
        if not saucenao.consented_at(session):
            saucenao.record_consent(session)  # the confirmed selection dialog is consent
        queued = saucenao.queue_selection(session, send, refresh=payload.refresh)
        session.commit()
    return {**plan, "send": len(send), "queued": queued}


@router.delete("/api/saucenao/queue")
def cancel_queue(session: Db) -> dict[str, Any]:
    """Drop the searches still waiting; a search already running finishes."""
    cancelled = saucenao.cancel_queued(session, "cancelled from the board")
    session.commit()
    return {"cancelled": cancelled}


@router.post("/api/saucenao/consent")
def consent(session: Db) -> dict[str, Any]:
    stamp = saucenao.record_consent(session)
    session.commit()
    return {"consented_at": stamp}


@router.get("/api/images/{image_id}/saucenao")
def image_result(session: Db, image_id: int) -> dict[str, Any]:
    get_image_or_404(session, image_id)
    return saucenao.result_out(session, saucenao.cached(session, image_id))


@router.post("/api/images/{image_id}/saucenao")
def search_image(
    image_id: int,
    refresh: Annotated[bool, Query(description="search again even when cached")] = False,
):
    """Run SauceNAO upload without holding a DB pool connection open during network I/O."""
    with SessionLocal() as session:
        image = get_image_or_404(session, image_id)
        if not refresh:
            row = saucenao.cached(session, image_id)
            if row is not None:
                return saucenao.result_out(session, row)
        try:
            saucenao.check_ready(session)
            if not saucenao.consented_at(session):
                raise SauceNaoError(
                    "consent",
                    "Confirm once that pictures may be sent to SauceNAO before searching.",
                )
            reason = saucenao.refusal(image)
            if reason:
                raise SauceNaoError("not_allowed", reason)
            blob = saucenao.upload_bytes(image)
        except SauceNaoError as exc:
            session.commit()
            return error_response(exc)
        except StageError as exc:
            raise HTTPException(status_code=410, detail=str(exc)) from exc
        except OSError as exc:
            raise HTTPException(status_code=500, detail=f"thumbnail failed: {exc}") from exc

    try:
        answer = saucenao.search(blob)
    except SauceNaoError as exc:
        with SessionLocal() as session:
            saucenao.start_cooldown(session, exc)
            session.commit()
        return error_response(exc)

    with SessionLocal() as session:
        from sqlalchemy import select

        from ..models import ReverseSearch

        if answer.quota:
            saucenao._set_json(
                session, saucenao.QUOTA_KEY, {**answer.quota, "at": saucenao.utcnow().isoformat()}
            )
            saucenao.pace(session, answer.quota)
        row = session.execute(
            select(ReverseSearch).where(
                ReverseSearch.image_id == image_id, ReverseSearch.provider == saucenao.PROVIDER
            )
        ).scalar_one_or_none()
        if row is None:
            row = ReverseSearch(image_id=image_id, provider=saucenao.PROVIDER)
            session.add(row)
        row.results = answer.results
        row.top_similarity = answer.results[0]["similarity"] if answer.results else None
        row.searched_at = saucenao.utcnow()
        session.commit()
        return saucenao.result_out(session, row)


__all__ = ["router"]
