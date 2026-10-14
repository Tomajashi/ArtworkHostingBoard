"""``board`` — the operator entry point (spec section 9: one image, two commands).

Everything the API can do from the UI is also reachable here, because both call the same
functions. That matters for a headless NAS box where the browser may never be opened, and
for the Phase 0 evaluation, which must run without a server at all.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import typer

from .db import init_db, session_scope
from .enums import JobType
from .settings import settings

app = typer.Typer(
    help="Anime Art Tagger: library scanning, tagging, character identification.",
    no_args_is_help=True,
)
models_app = typer.Typer(help="ONNX model cache.", no_args_is_help=True)
rules_app = typer.Typer(help="Artist import rules.", no_args_is_help=True)
app.add_typer(models_app, name="models")
app.add_typer(rules_app, name="rules")

JOB_TYPES = [t.value for t in JobType]


def _echo(data) -> None:
    typer.echo(json.dumps(data, indent=2, default=str))


def _progress(label: str):
    """A one-line progress callback for long CLI jobs."""

    def cb(progress, total: int | None = None) -> None:
        if total is None:
            done = int(getattr(progress, "walked", getattr(progress, "done", 0)))
            total = int(getattr(progress, "total", done))
        else:
            done = int(progress)
        typer.echo(f"\r{label}: {done}/{total}", nl=False, err=True)
        if done >= total:
            typer.echo("", err=True)

    return cb


# --------------------------------------------------------------------------- setup


@app.command("init-db")
def init_db_command(
    no_extensions: bool = typer.Option(False, help="Skip CREATE EXTENSION (needs a superuser)."),
) -> None:
    """Create the schema and pgvector extension if missing."""
    init_db(with_extensions=not no_extensions)
    typer.echo(f"Schema ready. Database: {settings.database_url.split('@')[-1]}")


@app.command("passwd")
def passwd_command(
    password: str | None = typer.Argument(None, help="Omit to be prompted (no echo)."),
) -> None:
    """Print a PASSWORD_HASH line for your .env."""
    from .api.deps import hash_password

    raw = password or typer.prompt("Password", hide_input=True)
    if len(raw) < 8:
        raise typer.BadParameter("Use at least 8 characters.")
    typer.echo(f"PASSWORD_HASH={hash_password(raw)}")


@app.command("config")
def config_command() -> None:
    """Show the effective settings (env + defaults, before UI overrides)."""
    data = settings.model_dump(mode="json")
    for key in ("password_hash", "session_secret", "hf_token"):
        if data.get(key):
            data[key] = "<redacted>"
    data["database_url"] = data["database_url"].split("@")[-1]
    _echo(data)


# --------------------------------------------------------------------------- library


@app.command("scan")
def scan_command(
    root: Path | None = typer.Option(None, "--root", help="Defaults to LIBRARY_PATH."),
    quiet: bool = typer.Option(False, help="Suppress the per-batch progress line."),
) -> None:
    """Walk the library and register new/changed files."""
    from .pipeline.scan import scan as run_scan

    init_db()
    with session_scope() as session:
        stats = run_scan(session, root=root, progress_cb=None if quiet else _progress("scan"))
    _echo(dataclasses.asdict(stats))


@app.command("stats")
def stats_command() -> None:
    """Recompute and print library statistics."""
    from .tasks.handlers import compute_stats

    init_db()
    with session_scope() as session:
        _echo(compute_stats(session))


@app.command("export")
def export_command(
    sidecar_dir: Path | None = typer.Option(
        None, "--sidecars", help="Also write <name>.tags.txt files here."
    ),
    limit: int | None = typer.Option(None, min=1, help="Only the first N images."),
) -> None:
    """Hardlink the library into EXPORT_PATH organised by artist."""
    from .pipeline.exporter import export_library

    init_db()
    with session_scope() as session:
        _echo(
            export_library(
                session,
                sidecar_dir=str(sidecar_dir) if sidecar_dir else None,
                limit=limit,
            )
        )


@app.command("duplicates")
def duplicates_command(
    limit: int = typer.Option(50, min=1, max=500, help="Groups to show."),
) -> None:
    """List exact perceptual-hash groups (nothing is ever auto-deleted)."""
    from sqlalchemy import func, select

    from .models import Image

    init_db()
    with session_scope() as session:
        rows = session.execute(
            select(Image.phash, func.count(Image.id))
            .where(Image.phash.is_not(None))
            .group_by(Image.phash)
            .having(func.count(Image.id) > 1)
            .order_by(func.count(Image.id).desc())
            .limit(limit)
        ).all()
        groups = [
            {
                "phash": phash,
                "count": count,
                "image_ids": list(
                    session.execute(
                        select(Image.id).where(Image.phash == phash).order_by(Image.id)
                    ).scalars()
                ),
            }
            for phash, count in rows
        ]
    _echo({"groups": groups})


# --------------------------------------------------------------------------- processing


@app.command("worker")
def worker_command(
    types: list[str] = typer.Option(  # noqa: B008
        None, "--type", help=f"Restrict to job types ({', '.join(JOB_TYPES)})."
    ),
    concurrency: int | None = typer.Option(None, min=1, max=16),
) -> None:
    """Run the queue worker until interrupted (this is the second container)."""
    from .tasks.worker import run_worker

    unknown = [t for t in (types or []) if t not in JOB_TYPES]
    if unknown:
        raise typer.BadParameter(f"Unknown job type(s): {', '.join(unknown)}")
    job_types = [JobType(t) for t in types] if types else None
    raise SystemExit(run_worker(types=job_types, concurrency=concurrency))


@app.command("run-once")
def run_once_command() -> None:
    """Claim and run a single job, inline. Handy for debugging one image."""
    from .tasks.worker import Worker

    init_db()
    worked = Worker(name="cli").run_once()
    typer.echo("Ran one job." if worked else "Nothing queued.")


@app.command("enqueue")
def enqueue_command(
    job_type: str = typer.Argument(help=f"One of: {', '.join(JOB_TYPES)}"),
    image_id: list[int] = typer.Option(  # noqa: B008
        [], "--image-id", help="Per-image job; repeat for several images."
    ),
    priority: int = typer.Option(20, min=0, max=100),
) -> None:
    """Queue work by hand (the API does the same thing for its buttons)."""
    from .pipeline import queue

    if job_type not in JOB_TYPES:
        raise typer.BadParameter(f"Unknown job type. Choose from: {', '.join(JOB_TYPES)}")
    init_db()
    created = 0
    with session_scope() as session:
        if image_id:
            for pk in image_id:
                if queue.enqueue(
                    session,
                    JobType(job_type),
                    {"image_id": pk},
                    priority=priority,
                    dedupe_key=f"{job_type}:{pk}",
                ):
                    created += 1
        else:
            if queue.enqueue(session, JobType(job_type), {}, priority=priority):
                created += 1
    typer.echo(f"Queued {created} {job_type} job(s).")


@app.command("backfill")
def backfill_command(
    stages: list[str] = typer.Option(  # noqa: B008
        None, "--stage", help=f"Which stages to backfill ({', '.join(JOB_TYPES)})."
    ),
    limit: int | None = typer.Option(None, min=1),
) -> None:
    """Queue work for images a stage has never produced results for."""
    from .pipeline.scan import enqueue_missing_work

    chosen = stages or ["tag", "detect", "embed"]
    unknown = [s for s in chosen if s not in JOB_TYPES]
    if unknown:
        raise typer.BadParameter(f"Unknown stage(s): {', '.join(unknown)}")
    init_db()
    with session_scope() as session:
        count = enqueue_missing_work(session, tuple(chosen), limit=limit)
    typer.echo(f"Queued {count} backfill job(s).")


# --------------------------------------------------------------------------- models


@models_app.command("list")
def models_list() -> None:
    """Show the model registry and what is cached on disk."""
    from .ml.store import disk_usage, registry_summary

    _echo({"models": registry_summary(), "disk_bytes": disk_usage()})


@models_app.command("download")
def models_download(
    key: str = typer.Argument(help="Model key, or 'all'."),
) -> None:
    """Fetch ONNX weights into MODELS_PATH (offline installs: run this once with internet)."""
    from .ml.store import registry_summary

    keys = [m["key"] for m in registry_summary()] if key == "all" else [key]
    for model_key in keys:
        typer.echo(f"Downloading {model_key} -> {settings.models_path}")
        _download_one(model_key)
    typer.echo("Done.")


def _download_one(key: str) -> None:
    """Pull the files declared for a model, reporting each one."""
    from .ml.store import REGISTRY, model_file

    spec = REGISTRY.get(key)
    if spec is None:
        raise typer.BadParameter(f"Unknown model key: {key}")
    for filename in spec.files:
        path = model_file(key, filename)
        typer.echo(f"  {filename}: {path}")


@models_app.command("remove")
def models_remove(key: str = typer.Argument(help="Model key to delete from the cache.")) -> None:
    from .ml.store import delete_model

    typer.echo(f"Deleted {key}." if delete_model(key) else f"Nothing cached for {key}.")


# --------------------------------------------------------------------------- artists


@rules_app.command("apply")
def rules_apply(
    limit: int | None = typer.Option(None, min=1, help="Only N untagged images."),
) -> None:
    """Run artist rules (and sidecars) over images with no artist tag."""
    from .pipeline.artist_rules import apply_rules

    init_db()
    with session_scope() as session:
        _echo(apply_rules(session, limit=limit))


@rules_app.command("bulk-assign")
def rules_bulk(
    folder: str = typer.Argument(help="Library-relative folder, e.g 'pixiv/7825782'."),
    artist: str = typer.Argument(help="Artist tag name."),
    limit: int | None = typer.Option(None, min=1, help="Cap the images touched."),
) -> None:
    """Tag every image under a folder with one artist (the manual fallback)."""
    from .pipeline.artist_rules import bulk_assign_folder

    init_db()
    with session_scope() as session:
        added = bulk_assign_folder(session, folder, artist, limit=limit)
    typer.echo(f"Tagged {added} image(s) as {artist!r}.")


# --------------------------------------------------------------------------- phase 0


@app.command("eval")
def eval_command(
    limit: int = typer.Option(500, min=1, help="How many sample images to process."),
    out: Path = typer.Option(Path("eval-report.html"), help="HTML report path."),
    labels: Path | None = typer.Option(
        None, "--labels", help="CSV of ground truth: image_id,kind,name (enables precision)."
    ),
    sample: str = typer.Option("random", "--sample", help="'random' or 'oldest'."),
    skip_tagger: bool = typer.Option(False, help="Skip WD14 (detection + clustering only)."),
) -> None:
    """Phase 0: measure the models on a sample and write an HTML report.

    This is the stop-and-look step from the build prompt. It runs the real pipeline code on
    a bounded sample, then reports detector recall, cluster purity, how many characters the
    tagger names, and a suggested distance threshold.
    """
    from .eval.report import run_evaluation

    init_db()
    with session_scope() as session:
        summary = run_evaluation(
            session,
            limit=limit,
            out_path=out,
            labels_path=labels,
            sample=sample,
            skip_tagger=skip_tagger,
            progress_cb=_progress("eval"),
        )
    _echo(summary)
    typer.echo(f"\nReport: {out.resolve()}")


if __name__ == "__main__":
    app()
