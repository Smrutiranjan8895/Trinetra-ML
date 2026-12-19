"""Resilient /ws/worker WebSocket client orchestrating Face, Liveness, and Multi-Camera Re-ID."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from pathlib import Path
from typing import Any

import cv2
import websockets

from trinetra_ml.capture.frame_queue import (
    CameraFrameQueues,
    FrameItem,
    decode_binary_frame,
    decode_jpeg_bgr,
    encode_binary_frame,
    encode_jpeg_bgr,
)
from trinetra_ml.config import MlConfig
from trinetra_ml.evidence.evidence_store import EvidenceStore
from trinetra_ml.face.detector import FaceDetector
from trinetra_ml.face.embedder import FaceEmbedder
from trinetra_ml.face.liveness import FaceLivenessChecker
from trinetra_ml.face.pipeline import FacePipeline
from trinetra_ml.gallery.face_gallery import FaceGallery
from trinetra_ml.protocol import (
    CameraConfigCommand,
    EnrollVoterCommand,
    StartFaceScanCommand,
    SyncFaceGalleryCommand,
    WorkerHealthEvent,
)
from trinetra_ml.reid.associator import GlobalTrackAssociator
from trinetra_ml.reid.osnet_embedder import OsnetEmbedder
from trinetra_ml.reid.person_detector import PersonDetector
from trinetra_ml.reid.pipeline import ReidPipeline

logger = logging.getLogger(__name__)


class TrinetraMlWorker:
    """Async WebSocket ML worker communicating with Verification Server (:4000/ws/worker)."""

    def __init__(self, config: MlConfig, models_dir: Path | str = "models") -> None:
        self.config = config
        models_path = Path(models_dir)

        self.gallery = FaceGallery()
        self.detector = FaceDetector(
            scrfd_onnx_path=models_path / "det_500m.onnx",
            device=config.ml_device,
        )
        self.embedder = FaceEmbedder(
            arcface_onnx_path=models_path / "w600k_mbf.onnx",
            device=config.ml_device,
        )
        self.liveness = FaceLivenessChecker(
            minifasnet_onnx_path=models_path / "minifasnet_v2.onnx",
            device=config.ml_device,
        )
        self.face_pipeline = FacePipeline(
            detector=self.detector,
            embedder=self.embedder,
            liveness=self.liveness,
            gallery=self.gallery,
        )

        self.evidence = EvidenceStore(max_items=250)
        self.person_detector = PersonDetector(
            yolo_onnx_path=models_path / "yolov8n.onnx",
            device=config.ml_device,
        )
        self.osnet_embedder = OsnetEmbedder(
            osnet_onnx_path=models_path / "osnet_x0_25.onnx",
            device=config.ml_device,
        )
        self.associator = GlobalTrackAssociator(
            t_assoc=config.t_assoc,
            t_margin=config.t_margin,
            t_gap_max_s=float(config.t_gap_max_s),
            rolling_window=config.rolling_window,
            min_crops_for_match=3,
        )
        self.reid_pipeline = ReidPipeline(
            detector=self.person_detector,
            embedder=self.osnet_embedder,
            associator=self.associator,
            evidence=self.evidence,
            min_crop_height=config.min_crop_height,
        )

        self.queues = CameraFrameQueues(max_queue_depth=config.max_queue_depth)
        self.camera_configs: dict[str, CameraConfigCommand] = {}
        self._frame_counts: dict[str, int] = {}
        self._stride_counters: dict[str, int] = {}
        self._last_fps_ts = time.monotonic()

    async def run_forever(self) -> None:
        backoff_s = 1.0
        headers = {"x-worker-secret": self.config.ml_worker_secret}

        while True:
            try:
                logger.info("Connecting to %s ...", self.config.vz_worker_ws_url)
                async with websockets.connect(
                    self.config.vz_worker_ws_url,
                    additional_headers=headers,
                    max_size=2 * 1024 * 1024,
                ) as ws:
                    logger.info("Connected to Verification Server /ws/worker")
                    backoff_s = 1.0
                    await asyncio.gather(
                        self._recv_loop(ws),
                        self._heartbeat_loop(ws),
                        self._processing_loop(ws),
                    )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("Worker disconnected (%s); retrying in %.1fs", exc, backoff_s)
                await asyncio.sleep(backoff_s)
                backoff_s = min(30.0, backoff_s * 2.0)

    async def _recv_loop(self, ws: Any) -> None:
        async for msg in ws:
            if isinstance(msg, bytes):
                await self._handle_binary_frame(msg)
            else:
                await self._handle_text_command(ws, msg)

    async def _handle_binary_frame(self, packet: bytes) -> None:
        try:
            camera_id, jpeg = decode_binary_frame(packet)
            frame_bgr = decode_jpeg_bgr(jpeg)
            if frame_bgr is None:
                return
            self.push_decoded_frame(camera_id, frame_bgr)
        except Exception as exc:
            logger.debug("Dropped malformed binary frame: %s", exc)

    def push_decoded_frame(self, camera_id: str, frame_bgr: Any) -> None:
        """Push a decoded BGR frame from WS or local/replay capture into the bounded queue."""
        self.queues.push(
            FrameItem(camera_id=camera_id, frame_bgr=frame_bgr, received_s=time.monotonic())
        )
        self._frame_counts[camera_id] = self._frame_counts.get(camera_id, 0) + 1

    async def _handle_text_command(self, ws: Any, raw: str) -> None:
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            return

        msg_type = data.get("type")
        if msg_type == "camera_config":
            cmd = CameraConfigCommand.model_validate(data)
            self.camera_configs[cmd.camera_id] = cmd
            logger.info("Camera %s configured: zone=%s status=%s", cmd.camera_id, cmd.zone, cmd.status)
        elif msg_type == "sync_face_gallery":
            sync = SyncFaceGalleryCommand.model_validate(data)
            loaded = self.gallery.replace_all(
                [(t.voter_id, t.embedding) for t in sync.templates]
            )
            logger.info("Synced %d face template(s) into in-memory gallery", loaded)
        elif msg_type == "reset_gallery":
            self.gallery.replace_all([])
            self.reid_pipeline.reset()
            logger.info("Cleared face gallery, Re-ID tracks, and evidence store (end-of-day)")
        elif msg_type == "start_face_scan":
            scan = StartFaceScanCommand.model_validate(data)
            asyncio.create_task(self._execute_face_scan(ws, scan))
        elif msg_type == "enroll_voter":
            enroll = EnrollVoterCommand.model_validate(data)
            asyncio.create_task(self._execute_enroll(ws, enroll))

    async def _execute_face_scan(self, ws: Any, cmd: StartFaceScanCommand) -> None:
        await asyncio.sleep(0.8)
        frames = self.queues.get_recent_frames(cmd.camera_id, count=5)
        result = await asyncio.to_thread(
            self._run_face_scan_with_track_binding,
            cmd,
            frames,
        )
        await ws.send(result.model_dump_json(exclude_none=True))
        logger.info(
            "Sent face_result session=%s voter=%s track=%s score=%.3f liveness=%s",
            cmd.session_id,
            cmd.claimed_voter_id,
            result.track_id,
            result.face_score,
            result.liveness,
        )

    def _run_face_scan_with_track_binding(self, cmd: StartFaceScanCommand, frames: list[Any]) -> Any:
        track_id: str | None = None
        track_candidates = []
        if frames:
            detected_faces = self.detector.detect(frames[-1])
            track_id, track_candidates = self.reid_pipeline.resolve_face_station_track(
                cmd.camera_id, detected_faces
            )
        result = self.face_pipeline.verify_from_frames(
            cmd.session_id,
            cmd.claimed_voter_id,
            frames,
            track_id=track_id,
        )
        result.track_candidates = track_candidates
        return result

    async def _execute_enroll(self, ws: Any, cmd: EnrollVoterCommand) -> None:
        await asyncio.sleep(1.2)
        frames = self.queues.get_recent_frames(cmd.camera_id, count=max(5, cmd.frames_required))
        result = await asyncio.to_thread(
            self.face_pipeline.enroll_from_frames,
            cmd.voter_id,
            frames,
            cmd.frames_required,
        )
        await ws.send(result.model_dump_json(exclude_none=True))
        logger.info("Sent enroll_result voter=%s success=%s", cmd.voter_id, result.success)

    async def _processing_loop(self, ws: Any) -> None:
        """Process queued camera frames for Re-ID sightings and annotated MJPEG previews."""
        while True:
            await asyncio.sleep(0.12)
            for cam_id, cfg in list(self.camera_configs.items()):
                if cfg.status != "online":
                    continue
                item = self.queues.pop_latest(cam_id)
                if item is None:
                    continue

                if cfg.zone == "UNASSIGNED":
                    continue

                # Run Re-ID person detection, tracking, and cross-camera association
                sightings, annotated = await asyncio.to_thread(
                    self.reid_pipeline.process_frame,
                    cam_id,
                    cfg.zone,
                    item.frame_bgr,
                    item.received_s,
                )

                for s in sightings:
                    await ws.send(s.model_dump_json(exclude_none=True))

                if cfg.zone == "FACE_STATION":
                    annotated = await asyncio.to_thread(self._overlay_faces, annotated)

                jpeg = encode_jpeg_bgr(annotated, quality=68)
                await ws.send(encode_binary_frame(cam_id, jpeg))

    def _overlay_faces(self, frame_bgr: Any) -> Any:
        out = frame_bgr.copy()
        faces = self.detector.detect(out)
        for idx, f in enumerate(faces[:2]):
            x1, y1, x2, y2 = (int(v) for v in f.bbox)
            color = (34, 197, 94) if idx == 0 else (148, 163, 184)
            cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                out,
                f"FACE {f.score:.2f}",
                (x1, max(16, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                1,
            )
        return out

    async def _heartbeat_loop(self, ws: Any) -> None:
        while True:
            await asyncio.sleep(self.config.heartbeat_interval_s)
            now = time.monotonic()
            dt = max(0.1, now - self._last_fps_ts)
            fps_map = {cam: round(cnt / dt, 2) for cam, cnt in self._frame_counts.items()}
            self._frame_counts.clear()
            self._last_fps_ts = now

            health = WorkerHealthEvent(
                worker_id="trinetra-ml-worker-1",
                device=self.config.ml_device,
                fps_by_camera=fps_map,
                queue_depth=self.queues.total_pending_depth(),
            )
            await ws.send(health.model_dump_json(exclude_none=True))
