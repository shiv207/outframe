"""Persistent local reconstruction jobs and manifest-scoped artifact delivery."""

import json
import logging
import shutil
import sqlite3
from collections.abc import Iterator
from contextlib import asynccontextmanager, closing, contextmanager
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from threading import Event, Thread
from typing import Any, Literal
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import FormData, UploadFile
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.formparsers import MultiPartException
from starlette.types import ASGIApp, Receive, Scope, Send

from .ingestion import MAX_PHOTOS, MIN_PHOTOS, PHOTO_EXTENSIONS, PhotoSet, decode_photos, probe
from .pipeline import Settings, reconstruct
from .scene import read_scene

PREFIX = "/api/v1/reconstructions"
MAX_UPLOAD_BYTES = 1024 * 1024 * 1024
MAX_MULTIPART_OVERHEAD = 64 * 1024
MAX_PENDING = 8
MAX_CONCURRENT_UPLOADS = 3
MAX_MEDIA_FILES = MAX_PHOTOS
INTEGER_SETTINGS = ("keyframes", "resolution", "gaussian_budget", "voxel_resolution", "optimization_steps")
TEXT_SETTINGS = ("device", "completion")
STATES = Literal["queued", "running", "completed", "failed", "cancelled"]
LOGGER = logging.getLogger(__name__)


class Job(BaseModel):
    id: str
    filename: str
    state: STATES
    stage: str | None
    settings: dict[str, Any]
    created_at: str
    updated_at: str
    error: str | None
    quality: str | dict[str, Any] | None
    cancel_requested: bool


class JobCancelled(Exception):
    pass


class WorkerStopping(Exception):
    pass


class UploadTooLarge(ValueError):
    pass


@dataclass(frozen=True)
class UploadSelection:
    media_type: Literal["video", "photos"]
    files: tuple[UploadFile, ...]
    filename: str


class QueueFull(Exception):
    pass


def _now() -> str:
    return datetime.now(UTC).isoformat()


class UploadLimits:
    """Bound request bodies before multipart parsing starts spooling files."""

    def __init__(self, app: ASGIApp):
        self.app = app
        self.active = 0

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["method"] != "POST" or scope["path"].rstrip("/") != PREFIX:
            await self.app(scope, receive, send)
            return
        if self.active >= MAX_CONCURRENT_UPLOADS:
            await JSONResponse({"detail": "Too many concurrent uploads"}, 429)(scope, receive, send)
            return
        total = 0
        limit = MAX_UPLOAD_BYTES + MAX_MULTIPART_OVERHEAD

        async def bounded_receive():
            nonlocal total
            message = await receive()
            total += len(message.get("body", b""))
            if total > limit:
                scope["outframe.upload_limit"] = True
                raise MultiPartException("Multipart upload exceeded the request size limit")
            return message

        self.active += 1
        try:
            await self.app(scope, bounded_receive, send)
        finally:
            self.active -= 1


class JobStore:
    def __init__(self, root: Path):
        self.root = root
        self.jobs = root / "jobs"
        self.database = root / "jobs.sqlite3"
        self.wake = Event()
        self.stopping = Event()

    @contextmanager
    def connect(self, *, write: bool = False) -> Iterator[sqlite3.Connection]:
        with closing(sqlite3.connect(self.database, timeout=10)) as db:
            db.row_factory = sqlite3.Row
            with db:
                if write:
                    db.execute("BEGIN IMMEDIATE")
                yield db

    def initialize(self) -> None:
        self.jobs.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("""CREATE TABLE IF NOT EXISTS jobs (
                id TEXT PRIMARY KEY,
                filename TEXT NOT NULL,
                input_name TEXT NOT NULL,
                settings TEXT NOT NULL,
                state TEXT NOT NULL,
                stage TEXT,
                error TEXT,
                quality TEXT,
                cancel_requested INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )""")
        with self.connect(write=True) as db:
            db.execute("""UPDATE jobs SET state = CASE WHEN cancel_requested THEN 'cancelled'
                ELSE 'queued' END, updated_at = ? WHERE state = 'running'""", (_now(),))

    @staticmethod
    def public(row: sqlite3.Row) -> Job:
        return Job(
            id=row["id"], filename=row["filename"], state=row["state"], stage=row["stage"],
            settings=json.loads(row["settings"]), created_at=row["created_at"], updated_at=row["updated_at"],
            error=row["error"], quality=json.loads(row["quality"]) if row["quality"] else None,
            cancel_requested=bool(row["cancel_requested"]),
        )

    def get(self, job_id: str) -> Job:
        with self.connect() as db:
            row = db.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        if row is None:
            raise HTTPException(404, "Reconstruction does not exist")
        return self.public(row)

    def list(self) -> list[Job]:
        with self.connect() as db:
            rows = db.execute("SELECT * FROM jobs ORDER BY created_at DESC, id DESC").fetchall()
        return [self.public(row) for row in rows]

    def enqueue(self, job_id: str, filename: str, input_name: str, settings: Settings) -> Job:
        timestamp = _now()
        with self.connect(write=True) as db:
            pending = db.execute("SELECT count(*) FROM jobs WHERE state IN ('queued', 'running')").fetchone()[0]
            if pending >= MAX_PENDING:
                raise QueueFull
            db.execute("""INSERT INTO jobs (id, filename, input_name, settings, state, created_at, updated_at)
                VALUES (?, ?, ?, ?, 'queued', ?, ?)""",
                (job_id, filename, input_name, json.dumps(asdict(settings)), timestamp, timestamp),
            )
            row = db.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        self.wake.set()
        return self.public(row)

    def cancel(self, job_id: str) -> Job:
        with self.connect(write=True) as db:
            db.execute("""UPDATE jobs SET cancel_requested = 1, updated_at = ?,
                state = CASE WHEN state = 'queued' THEN 'cancelled' ELSE state END
                WHERE id = ? AND state IN ('queued', 'running') AND cancel_requested = 0""",
                (_now(), job_id),
            )
        return self.get(job_id)

    def claim(self) -> sqlite3.Row | None:
        with self.connect(write=True) as db:
            row = db.execute("SELECT * FROM jobs WHERE state = 'queued' ORDER BY created_at, id LIMIT 1").fetchone()
            if row is not None:
                db.execute("UPDATE jobs SET state = 'running', updated_at = ? WHERE id = ?", (_now(), row["id"]))
        return row

    def check_cancel(self, job_id: str) -> None:
        with self.connect() as db:
            row = db.execute("SELECT cancel_requested FROM jobs WHERE id = ?", (job_id,)).fetchone()
        if row[0]:
            raise JobCancelled
        if self.stopping.is_set():
            raise WorkerStopping

    def progress(self, job_id: str, stage: str) -> None:
        self.check_cancel(job_id)
        with self.connect(write=True) as db:
            db.execute("UPDATE jobs SET stage = ?, updated_at = ? WHERE id = ?", (stage, _now(), job_id))

    def finish(self, job_id: str, state: str, *, quality: Any = None, error: str | None = None) -> None:
        with self.connect(write=True) as db:
            db.execute("""UPDATE jobs SET state = CASE WHEN cancel_requested THEN 'cancelled' ELSE ? END,
                quality = CASE WHEN cancel_requested THEN NULL ELSE ? END,
                error = CASE WHEN cancel_requested THEN NULL ELSE ? END, updated_at = ?
                WHERE id = ? AND state = 'running'""",
                (state, json.dumps(quality) if quality is not None else None, error, _now(), job_id),
            )

    def run(self) -> None:
        while not self.stopping.is_set():
            self.wake.clear()
            row = self.claim()
            if row is None:
                self.wake.wait(timeout=1)
                continue
            job_id = row["id"]
            job_dir = self.jobs / job_id
            output = job_dir / "scene"
            try:
                self.check_cancel(job_id)
                output.mkdir(exist_ok=True)
                if not (output / "scene.json").is_file():
                    input_path = job_dir / row["input_name"]
                    if input_path.name == "photos.json":
                        photo_manifest = json.loads(input_path.read_text())
                        image_paths = tuple((job_dir / item).resolve() for item in photo_manifest["files"])
                        if any(job_dir.resolve() not in path.parents for path in image_paths):
                            raise ValueError("Photo set contains an invalid stored path")
                        source = PhotoSet(
                            image_paths, tuple(photo_manifest["filenames"]), photo_manifest["name"],
                        )
                    else:
                        source = input_path
                    reconstruct(
                        source, output, Settings(**json.loads(row["settings"])),
                        progress=lambda stage: self.progress(job_id, stage),
                        check_cancel=lambda: self.check_cancel(job_id),
                    )
                manifest = read_scene(output)
                self.finish(job_id, "completed", quality=manifest.get("quality"))
            except JobCancelled:
                self.finish(job_id, "cancelled")
            except WorkerStopping:
                self.finish(job_id, "queued")
            except Exception as exc:
                LOGGER.exception("Reconstruction %s failed", job_id)
                self.finish(job_id, "failed", error=str(exc)[:800] or type(exc).__name__)

    def scene(self, job_id: str) -> dict[str, Any]:
        job = self.get(job_id)
        if job.state != "completed":
            raise HTTPException(409, "The reconstruction has no published scene")
        try:
            return json.loads((self.jobs / job_id / "scene" / "scene.json").read_text())
        except (OSError, ValueError) as exc:
            raise HTTPException(500, "The published scene manifest is unavailable") from exc


def _request_options(form: FormData) -> tuple[UploadSelection, Settings]:
    videos = form.getlist("video")
    photos = form.getlist("photos")
    if videos and photos:
        raise HTTPException(422, "Upload either one video or a photo set, not both")
    if videos:
        if len(videos) != 1 or not isinstance(videos[0], UploadFile) or not videos[0].filename:
            raise HTTPException(422, "Upload one MP4 or MOV video")
        files = (videos[0],)
        media_type: Literal["video", "photos"] = "video"
        filename = files[0].filename.replace("\\", "/").split("/")[-1]
        if len(filename) > 255:
            raise HTTPException(422, "Video filename is too long")
        if Path(filename).suffix.lower() not in {".mp4", ".mov"}:
            raise HTTPException(422, "Choose an MP4 or MOV video")
    else:
        if not MIN_PHOTOS <= len(photos) <= MAX_PHOTOS or any(
            not isinstance(photo, UploadFile) or not photo.filename for photo in photos
        ):
            raise HTTPException(422, f"Upload between {MIN_PHOTOS} and {MAX_PHOTOS} photos")
        files = tuple(photos)
        media_type = "photos"
        for photo in files:
            if Path(photo.filename).suffix.lower() not in PHOTO_EXTENSIONS:
                raise HTTPException(422, "Photo sets support JPG, PNG, and WebP images")
        filename = f"Photo set ({len(files)} images)"
    if sum(upload.size or 0 for upload in files) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "Upload exceeds the 1 GiB media size limit")
    items = [(key, value) for key, value in form.multi_items() if key not in {"video", "photos"}]
    options = {key: value for key, value in items}
    if len(options) != len(items) or set(options) - {"profile", *INTEGER_SETTINGS, *TEXT_SETTINGS}:
        raise HTTPException(422, "Unexpected or duplicate reconstruction settings")
    try:
        overrides = {key: int(options[key]) for key in INTEGER_SETTINGS if key in options}
        overrides.update({key: options[key] for key in TEXT_SETTINGS if key in options})
        settings = Settings.for_profile(options.get("profile", "default"), **overrides)
    except (TypeError, ValueError) as exc:
        raise HTTPException(422, str(exc)) from exc
    return UploadSelection(media_type, files, filename), settings


def _save_upload(upload: UploadFile, path: Path) -> None:
    total = 0
    with path.open("xb") as target:
        while chunk := upload.file.read(1024 * 1024):
            total += len(chunk)
            if total > MAX_UPLOAD_BYTES:
                raise UploadTooLarge("Video exceeds the upload size limit")
            target.write(chunk)
    probe(path)


def _save_photo_set(selection: UploadSelection, job_dir: Path) -> str:
    image_dir = job_dir / "source-images"
    image_dir.mkdir()
    total = 0
    stored_paths = []
    filenames = []
    for index, upload in enumerate(selection.files):
        original_name = upload.filename.replace("\\", "/").split("/")[-1]
        suffix = Path(original_name).suffix.lower()
        path = image_dir / f"{index:03d}{suffix}"
        with path.open("xb") as target:
            while chunk := upload.file.read(1024 * 1024):
                total += len(chunk)
                if total > MAX_UPLOAD_BYTES:
                    raise UploadTooLarge("Photo set exceeds the 1 GiB media size limit")
                target.write(chunk)
        stored_paths.append(path)
        filenames.append(original_name)
    photo_set = PhotoSet(tuple(stored_paths), tuple(filenames), selection.filename)
    decode_photos(photo_set)
    manifest = {
        "name": selection.filename,
        "files": [path.relative_to(job_dir).as_posix() for path in stored_paths],
        "filenames": filenames,
    }
    (job_dir / "photos.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return "photos.json"


def create_app(root: Path, frontend: Path | None = None) -> FastAPI:
    store = JobStore(root.resolve())

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # An OS lock is released on process exit, including after a crash.
        import fcntl

        store.root.mkdir(parents=True, exist_ok=True)
        with (store.root / "worker.lock").open("a") as lock:
            try:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError("Another Outframe worker is using this artifact directory") from exc
            store.initialize()
            store.stopping.clear()
            worker = Thread(target=store.run, name="outframe-reconstruction", daemon=True)
            worker.start()
            try:
                yield
            finally:
                store.stopping.set()
                store.wake.set()
                await run_in_threadpool(worker.join)

    app = FastAPI(title="Outframe", version="1", lifespan=lifespan)
    app.add_middleware(UploadLimits)

    @app.post(PREFIX, status_code=202)
    async def submit(request: Request) -> Job:
        try:
            async with request.form(max_files=MAX_MEDIA_FILES, max_fields=8, max_part_size=16 * 1024) as form:
                selection, settings = _request_options(form)
                job_id = uuid4().hex
                job_dir = store.jobs / job_id
                job_dir.mkdir()
                committed = False
                try:
                    if selection.media_type == "video":
                        input_name = f"source{Path(selection.files[0].filename).suffix.lower()}"
                        await run_in_threadpool(_save_upload, selection.files[0], job_dir / input_name)
                    else:
                        input_name = await run_in_threadpool(_save_photo_set, selection, job_dir)
                    job = await run_in_threadpool(
                        store.enqueue, job_id, selection.filename, input_name, settings,
                    )
                    committed = True
                    return job
                except UploadTooLarge as exc:
                    raise HTTPException(413, str(exc)) from exc
                except QueueFull as exc:
                    raise HTTPException(429, "The reconstruction queue is full") from exc
                except ValueError as exc:
                    raise HTTPException(422, str(exc)) from exc
                except RuntimeError as exc:
                    raise HTTPException(503, str(exc)) from exc
                finally:
                    if not committed:
                        await run_in_threadpool(shutil.rmtree, job_dir)
        except StarletteHTTPException as exc:
            if request.scope.get("outframe.upload_limit"):
                raise HTTPException(413, "Uploaded media exceeds the 1 GiB size limit") from exc
            raise

    @app.get(PREFIX)
    def list_jobs() -> list[Job]:
        return store.list()

    @app.get(f"{PREFIX}/{{job_id}}/status")
    @app.get(f"{PREFIX}/{{job_id}}")
    def get_job(job_id: str) -> Job:
        return store.get(job_id)

    @app.delete(f"{PREFIX}/{{job_id}}")
    def cancel(job_id: str) -> Job:
        return store.cancel(job_id)

    @app.get(f"{PREFIX}/{{job_id}}/scene")
    def scene(job_id: str) -> dict[str, Any]:
        return store.scene(job_id)

    @app.get(f"{PREFIX}/{{job_id}}/metrics")
    def metrics(job_id: str) -> dict[str, Any]:
        return store.scene(job_id).get("metrics", {})

    @app.get(f"{PREFIX}/{{job_id}}/artifacts")
    def list_artifacts(job_id: str) -> dict[str, str]:
        return store.scene(job_id).get("artifacts", {})

    @app.get(f"{PREFIX}/{{job_id}}/artifacts/{{filename}}")
    def artifact(job_id: str, filename: str) -> FileResponse:
        media_type = list_artifacts(job_id).get(filename)
        directory = (store.jobs / job_id / "scene").resolve()
        path = (directory / filename).resolve()
        if not media_type or filename != Path(filename).name or path.parent != directory or not path.is_file():
            raise HTTPException(404, "Artifact does not exist")
        return FileResponse(path, media_type=media_type, filename=filename, content_disposition_type="inline")

    if frontend is not None and (frontend / "index.html").is_file():
        app.mount("/", StaticFiles(directory=frontend, html=True), name="workspace")
    return app
