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


@app.command("library-target")
def library_target_command(
    clear: bool = typer.Option(False, "--clear", help="Forget the pending change (applied)."),
) -> None:
    """Print the pending library location from Settings as .env lines (for set-library)."""
    from .pipeline import location

    with session_scope() as session:
        if clear:
            location.clear_pending(session)
            return
        target = location.get_pending(session)
    if target:
        typer.echo("\n".join(location.env_lines(target)))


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
    for key in (
        "password_hash",
        "postgres_password",
        "session_secret",
        "hf_token",
        "saucenao_api_key",
    ):
        if data.get(key):
            data[key] = "<redacted>"
    data["database_url"] = data["database_url"].split("@")[-1]
    _echo(data)


# --------------------------------------------------------------------------- library


@app.command("scan")
def scan_command(
    root: Path | None = typer.Option(None, "--root", help="Defaults to LIBRARY_PATH."),
    quiet: bool = typer.Option(False, help="Suppress the per-batch progress line."),
    force_missing: bool = typer.Option(
        False, help="Flag vanished files missing even if most of the library is gone."
    ),
) -> None:
    """Walk the library and register new/changed files."""
    from .pipeline.scan import scan as run_scan

    init_db()
    with session_scope() as session:
        stats = run_scan(
            session,
            root=root,
            progress_cb=None if quiet else _progress("scan"),
            force_missing=force_missing,
        )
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
    by: str = typer.Option("character", help="Folders by: character,artist,series."),
    sidecars: bool = typer.Option(False, help="Also write <id>.json tag files."),
    limit: int | None = typer.Option(None, min=1, help="Only the first N images."),
) -> None:
    """Link the library into EXPORT_PATH, one folder per character (and/or artist)."""
    from .pipeline.exporter import export_library

    init_db()
    with session_scope() as session:
        _echo(
            export_library(
                session,
                by=tuple(b.strip() for b in by.split(",") if b.strip()),
                sidecars=sidecars,
                limit=limit,
            )
        )


@app.command("duplicates")
def duplicates_command(
    limit: int = typer.Option(50, min=1, max=500, help="Groups to show."),
    regroup: bool = typer.Option(False, help="Recompute near-duplicate groups first."),
) -> None:
    """List near-duplicate groups (nothing is ever auto-deleted)."""
    from sqlalchemy import func, select

    from .models import Image

    init_db()
    with session_scope() as session:
        if regroup:
            from .pipeline.dedup import regroup_duplicates

            _echo(regroup_duplicates(session))
        rows = session.execute(
            select(Image.dup_group, func.count(Image.id))
            .where(Image.dup_group.is_not(None))
            .group_by(Image.dup_group)
            .order_by(func.count(Image.id).desc())
            .limit(limit)
        ).all()
        groups = [
            {
                "group": group,
                "count": count,
                "image_ids": list(
                    session.execute(
                        select(Image.id).where(Image.dup_group == group).order_by(Image.id)
                    ).scalars()
                ),
            }
            for group, count in rows
        ]
    _echo({"groups": groups})


@app.command("gc")
def gc_command(
    dry_run: bool = typer.Option(
        False, "--dry-run", help="Report what would be removed without deleting anything."
    ),
) -> None:
    """Clean orphaned thumbnails, detection crops, excess previews, and stale temps."""
    from .overrides import apply_overrides
    from .pipeline.gc import collect_garbage

    init_db()
    with session_scope() as session:
        apply_overrides(session)
        stats = collect_garbage(session, dry_run=dry_run)
    _echo({"dry_run": dry_run, **stats.to_dict()})


@app.command("doctor")
def doctor_command(
    sample: int = typer.Option(20, min=0, max=500, help="Files to read for a speed test."),
) -> None:
    """Check mounts, permissions, database and models (run this first on a NAS)."""
    import os
    import time

    from .db import engine
    from .ml.store import model_available
    from .pipeline.scan import iter_files

    report: dict = {"uid": os.getuid() if hasattr(os, "getuid") else None}
    report["gid"] = os.getgid() if hasattr(os, "getgid") else None
    report["groups"] = os.getgroups() if hasattr(os, "getgroups") else None
    problems: list[str] = []

    lib = settings.library_path
    report["library"] = {"path": str(lib), "exists": lib.exists()}
    if lib.exists():
        report["library"]["readable"] = os.access(lib, os.R_OK | os.X_OK)
        report["library"]["writable"] = os.access(lib, os.W_OK)
        report["library"]["allow_delete"] = settings.allow_delete
        if report["library"]["writable"] and not settings.allow_delete:
            problems.append("library is writable: mount it read-only (:ro) for safety")
        if settings.allow_delete and not report["library"]["writable"]:
            problems.append(
                "ALLOW_DELETE=true but the library is read-only: set LIBRARY_MODE=rw and give "
                "the NAS account write access"
            )
        try:
            top = sorted(p.name for p in lib.iterdir())[:15]
        except OSError as exc:
            top = [f"<cannot list: {exc}>"]
            problems.append(f"cannot list the library: {exc}")
        report["library"]["top_level"] = top
        if not top:
            problems.append("library is empty: is the NAS share mounted on the host?")
        if sample:
            started, read_bytes, files = time.monotonic(), 0, 0
            for path, _st in iter_files(lib):
                try:
                    with path.open("rb") as fh:
                        read_bytes += len(fh.read())
                    files += 1
                except OSError as exc:
                    problems.append(f"cannot read {path}: {exc}")
                    break
                if files >= sample:
                    break
            elapsed = max(time.monotonic() - started, 1e-6)
            report["library"]["read_test"] = {
                "files": files,
                "mb": round(read_bytes / 1e6, 1),
                "mb_per_s": round(read_bytes / 1e6 / elapsed, 1),
            }
    else:
        problems.append(f"{lib} does not exist inside the container (check the volume)")

    for name, path in (("data", settings.data_path), ("models", settings.models_path)):
        writable = path.exists() and os.access(path, os.W_OK)
        report[name] = {"path": str(path), "writable": writable}
        if not writable:
            problems.append(f"{path} is not writable by uid {report['uid']} (check PUID/PGID)")
    if settings.export_path:
        writable = settings.export_path.exists() and os.access(settings.export_path, os.W_OK)
        report["export"] = {"path": str(settings.export_path), "writable": writable}
        if not writable:
            problems.append(f"EXPORT_PATH {settings.export_path} is not writable")

    try:
        with engine.connect() as conn:
            conn.exec_driver_sql("select 1")
        report["database"] = {"ok": True, "url": settings.database_url.split("@")[-1]}
    except Exception as exc:  # noqa: BLE001
        report["database"] = {"ok": False, "error": str(exc)[:300]}
        problems.append("database unreachable")

    report["models"] = {
        key: model_available(key)
        for key in (settings.tagger_model, settings.detector_model, settings.embed_model)
    }
    for key, ok in report["models"].items():
        if not ok:
            problems.append(f"model {key} missing and downloads are disabled")
    try:
        import onnxruntime as ort

        report["onnx_providers"] = {
            "available": ort.get_available_providers(),
            "requested": settings.onnx_providers,
        }
        missing = [p for p in settings.onnx_providers if p not in ort.get_available_providers()]
        if missing:
            problems.append(f"ONNX provider(s) {missing} not in this image; CPU will be used")
    except Exception as exc:  # noqa: BLE001
        problems.append(f"onnxruntime import failed: {exc}")

    report["problems"] = problems
    _echo(report)
    raise SystemExit(1 if problems else 0)


@app.command("migrate")
def migrate_command() -> None:
    """Apply database migrations (the API also does this at startup)."""
    from .db import migrate

    migrate()
    typer.echo("Database is at the latest revision.")


# --------------------------------------------------------------------------- processing


@app.command("serve")
def serve_command(
    host: str = typer.Option("0.0.0.0", help="Address to listen on."),
    port: int = typer.Option(8000, help="Plain HTTP port."),
) -> None:
    """Run the web app: HTTP on PORT and, for the phone app, HTTPS on HTTPS_LISTEN_PORT."""
    from .server import serve

    serve(host=host, port=port)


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
    key: str = typer.Argument(
        "default", help="Model key, 'default' (the three selected models) or 'all'."
    ),
) -> None:
    """Fetch ONNX weights into MODELS_PATH (offline installs: run this once with internet)."""
    from .ml.store import REGISTRY

    if key == "all":
        keys = sorted(REGISTRY)
    elif key == "default":
        keys = [settings.tagger_model, settings.detector_model, settings.embed_model]
    else:
        keys = [key]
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
