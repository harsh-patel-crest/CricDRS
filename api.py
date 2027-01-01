"""Local HTTP interface to the single-delivery CricDRS pipeline."""
import asyncio
import json
import logging
import os
import shutil
from argparse import Namespace
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal
from uuid import UUID, uuid4

import cv2
from fastapi import FastAPI, HTTPException, Query, Response, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field

import run_auto
from drs_core.ball_input import resolve_ball_model
from drs_core.metrology import DEFAULT_PITCH_LENGTH
from drs_core.reviews import validate_delivery_args

ROOT = Path(__file__).resolve().parent
MAX_UPLOAD = 128 * 1024**2
MAX_DECODED = 2 * 1024**3
MAX_PENDING = 5
logger = logging.getLogger(__name__)


class ReviewOptions(BaseModel):
    """One clip, with optional facts established by a reviewer."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    review: Literal["lbw", "wide", "bowled", "auto", "runout", "noball", "ball"] = "lbw"
    ball_input: Literal["3frame", "rgb"] = Field(
        "3frame", description="Use the bundled small 3-frame model or the legacy RGB best.pt.")
    check: bool = Field(False, description="Run inference without rendering replay videos")
    width: int = Field(720, ge=180, le=2160, multiple_of=18,
                       description="Replay short edge in pixels. Zoom keeps the source resolution.")
    pitch_length: float = Field(DEFAULT_PITCH_LENGTH, gt=0, description="Pitch length in metres")
    lens: Literal["auto", "off"] = "auto"
    project_estimated: bool = True
    batter_hand: Literal["RHB", "LHB"] | None = None
    capture_fps: float | None = Field(None, gt=0)
    delivery: Literal["legal", "no-ball", "unknown"] = "unknown"
    first_contact: Literal["pad", "bat", "simultaneous", "none", "unknown"] = "unknown"
    shot: Literal["played", "no-shot", "unknown"] = "unknown"
    contact_frame: int | None = Field(None, ge=0)
    wicket_event: Literal["unknown", "delivered-ball", "intact", "other"] = "unknown"
    wide_guide_m: float = .89
    wide_reach: Literal["unknown", "beyond", "within"] = "unknown"
    wide_profile: Literal["t20i", "odi", "test", "mcc"] = "t20i"
    batter_height_m: float | None = None
    shoulder_height_m: float | None = None
    release_legs_m: tuple[float, float] | None = None
    crossing_legs_m: tuple[float, float] | None = None
    wide_release_frame: int | None = None
    short_balls_before: int | None = None
    short_ball_limit: int | None = None
    wide_passed: bool = False
    wide_body_contact: bool = False
    test_strict_leg: bool = False
    wide_match: str | None = None
    waist_height_m: float | None = None
    wide_guard_m: float | None = None
    wide_start_frame: int | None = None
    break_frame: int | None = Field(None, ge=0)
    wicket_mode: Literal["auto", "bails", "led", "contact"] = "auto"
    wicket_box: tuple[int, int, int, int] | None = None
    crease_point: tuple[int, int] | None = None
    runout_decision: Literal["out", "not-out"] | None = None

    @staticmethod
    def error(message: str):
        """Adapt the shared CLI validator's parser.error hook to HTTP."""
        raise HTTPException(422, message)

    def pipeline_args(self, models: Path, device: str) -> Namespace:
        args = Namespace(review_mode=self.review, model_dir=models, device=device,
                         **self.model_dump(exclude={"review"}))
        args.ball_model, args.ball_input = resolve_ball_model(mode=self.ball_input, model_dir=models)
        validate_delivery_args(self, args)
        if self.contact_frame is not None and self.first_contact not in ("bat", "pad", "simultaneous"):
            self.error("contact_frame requires a reviewed first_contact")
        return args


class Job(BaseModel):
    job_id: UUID
    status: Literal["queued", "running", "completed", "failed"] = "queued"
    status_url: str
    result: dict | None = None
    artifacts: dict[str, str] = Field(default_factory=dict)
    error: str | None = None


def check_clip(video: Path) -> str | None:
    """Count actual frames without retaining them. Container frame counts can be wrong."""
    cap = cv2.VideoCapture(str(video))
    try:
        decoded = 0
        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                break
            decoded += frame.nbytes
            if decoded > MAX_DECODED:
                return "Clip exceeds the 2 GiB decoded frame budget. Trim to one delivery."
        if not decoded:
            return "Cannot decode the uploaded video."
    finally:
        cap.release()
    return None


def portable_json(data: str, *directories: Path) -> str:
    """Strip local directory prefixes in both ASCII-escaped and UTF-8 pipeline JSON."""
    for path in directories:
        for ascii_only in (True, False):
            prefix = json.dumps(str(path) + os.sep, ensure_ascii=ascii_only)[1:-1]
            data = data.replace(prefix, "")
    return data


def process(job: Job, video: Path, args: Namespace) -> Job:
    """Run off the event loop. Only publish files after the pipeline returns."""
    output = video.parent / "artifacts"
    try:
        error = check_clip(video)
        if error:
            return job.model_copy(update=dict(status="failed", error=error))
        output.mkdir()
        result = run_auto.assess(video, output, args)
        directories = (output, video.parent, args.model_dir, ROOT)
        result.pop("folder", None)
        result = json.loads(portable_json(json.dumps(result, allow_nan=False), *directories))
        artifacts = {}
        for path in sorted(output.iterdir()):
            if not path.is_file() or path.is_symlink() or path.suffix not in {".json", ".mp4", ".png"}:
                continue
            if path.suffix == ".json":
                data = path.read_text(encoding="utf8")
                cleaned = portable_json(data, *directories)
                if cleaned != data:
                    path.write_text(cleaned, encoding="utf8")
            artifacts[path.name] = f"{job.status_url}/artifacts/{path.name}"
        error = result.get("error")
        if result.get("drs") == "ERROR":
            error = result.get("reason") or "DRS processing failed."
        elif result.get("zoom") == "ERROR":
            error = result.get("zoom_reason") or "Zoom processing failed."
        return job.model_copy(update=dict(status="failed" if error else "completed",
                                          result=result, artifacts=artifacts, error=error))
    except (Exception, SystemExit):
        logger.exception("Review %s failed", job.job_id)
        return job.model_copy(update=dict(status="failed", error="Processing failed. Check server logs."))
    finally:
        video.unlink(missing_ok=True)


def create_app(*, output_dir: Path = ROOT / "output" / "api",
               model_dir: Path = ROOT / "downloads", device: str = "auto") -> FastAPI:
    output_dir, model_dir = output_dir.resolve(), model_dir.resolve()
    if device not in ("auto", "cuda:0", "cpu"):
        raise ValueError("DRS_DEVICE must be auto, cuda:0 or cpu")
    active: dict[UUID, Job] = {}

    async def worker(queue):
        while (item := await queue.get()) is not None:
            job, video, args = item
            job.status = "running"
            try:
                finished = await asyncio.to_thread(process, job, video, args)
                report = video.parent / "job.json"
                await asyncio.to_thread(report.write_text, finished.model_dump_json(), encoding="utf8")
            except Exception:
                logger.exception("Could not finalize job %s", job.job_id)
            finally:
                del active[job.job_id]

    @asynccontextmanager
    async def lifespan(app):
        output_dir.mkdir(parents=True, exist_ok=True)
        queue = app.state.queue = asyncio.Queue()
        task = asyncio.create_task(worker(queue))
        try:
            yield
        finally:
            queue.put_nowait(None)
            await task

    app = FastAPI(title="CricDRS", lifespan=lifespan,
                  description="Upload one delivery, poll its status URL and download available replays.")

    def missing_models(args):
        if args.review_mode == "noball":
            required = [model_dir / "yolov8n-pose.pt"]
        elif args.review_mode == "runout":
            return []  # Manual and visual wicket reviews can run without models.
        elif args.review_mode == "ball":
            required = [args.ball_model]
        else:
            required = [model_dir / "calibration.tflite", args.ball_model]
        return [path.name for path in required if not path.is_file()]

    @app.get("/health")
    async def health():
        args = ReviewOptions().pipeline_args(model_dir, device)
        return {"status": "ok", "device": device, "missing_models": missing_models(args),
                "ball_input": args.ball_input, "ball_model": args.ball_model.name,
                "active_jobs": len(active), "capacity": MAX_PENDING}

    @app.post("/jobs", status_code=202)
    async def submit(video: UploadFile, options: Annotated[ReviewOptions, Query()],
                     response: Response) -> Job:
        """Send multipart field video. Supply review options as query parameters."""
        args = options.pipeline_args(model_dir, device)
        suffix = Path(video.filename or "").suffix.lower()
        if suffix not in run_auto.EXTENSIONS:
            raise HTTPException(415, "Use MP4, MOV, M4V, AVI, MKV or WebM.")
        if not video.size:
            raise HTTPException(422, "Empty video.")
        if video.size > MAX_UPLOAD:
            raise HTTPException(413, "Maximum upload is 128 MiB.")
        if missing := missing_models(args):
            raise HTTPException(503, f"Missing model files: {', '.join(missing)}")
        if len(active) >= MAX_PENDING:
            raise HTTPException(503, "Review queue full.", headers={"Retry-After": "30"})

        job_id = uuid4()
        job = Job(job_id=job_id, status_url=f"/jobs/{job_id}")
        directory = output_dir / str(job_id)
        directory.mkdir()
        source = directory / f"delivery{suffix}"
        active[job_id] = job
        try:
            with source.open("xb") as dest:
                await asyncio.to_thread(shutil.copyfileobj, video.file, dest)
            app.state.queue.put_nowait((job, source, args))
        except BaseException:
            del active[job_id]
            source.unlink(missing_ok=True)
            directory.rmdir()
            raise
        response.headers["Location"] = job.status_url
        return job

    @app.get("/jobs/{job_id}")
    async def status(job_id: UUID) -> Job:
        """Completed includes partial and inconclusive reviews. Inspect result for decisions."""
        if job_id in active:
            return active[job_id]
        directory = output_dir / str(job_id)
        if not directory.is_dir():
            raise HTTPException(404, "Unknown job.")
        try:
            return Job.model_validate_json((directory / "job.json").read_bytes())
        except (OSError, ValueError):
            return Job(job_id=job_id, status_url=f"/jobs/{job_id}", status="failed",
                       error="Job interrupted or report unavailable. Resubmit the clip.")

    @app.get("/jobs/{job_id}/artifacts/{filename}", response_class=FileResponse)
    async def artifact(job_id: UUID, filename: str):
        job = await status(job_id)
        path = output_dir / str(job_id) / "artifacts" / filename
        if filename not in job.artifacts or path.is_symlink() or not path.is_file():
            raise HTTPException(404, "Unknown artifact.")
        return FileResponse(path, filename=filename)

    return app


app = create_app(model_dir=Path(os.getenv("DRS_MODEL_DIR", ROOT / "downloads")),
                 output_dir=Path(os.getenv("DRS_OUTPUT_DIR", ROOT / "output" / "api")),
                 device=os.getenv("DRS_DEVICE", "auto"))
