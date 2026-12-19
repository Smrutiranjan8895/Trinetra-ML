"""Binary frame packet framing and bounded per-camera queues (TRD §8)."""

from __future__ import annotations

import struct
import threading
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np


def encode_binary_frame(camera_id: str, jpeg_bytes: bytes) -> bytes:
    """Encode [2-byte big-endian cam_id len][cam_id UTF-8][JPEG bytes] matching Node ws/hub.ts."""
    cam_bytes = camera_id.encode("utf-8")
    return struct.pack(">H", len(cam_bytes)) + cam_bytes + jpeg_bytes


def decode_binary_frame(packet: bytes) -> tuple[str, bytes]:
    """Decode binary frame packet sent by Node /ws/worker."""
    if len(packet) < 4:
        raise ValueError("Packet too short for binary frame header")
    (id_len,) = struct.unpack(">H", packet[:2])
    if len(packet) < 2 + id_len:
        raise ValueError("Truncated camera_id in binary frame packet")
    camera_id = packet[2 : 2 + id_len].decode("utf-8")
    jpeg = packet[2 + id_len :]
    return camera_id, jpeg


def decode_jpeg_bgr(jpeg_bytes: bytes) -> np.ndarray | None:
    arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def encode_jpeg_bgr(frame_bgr: np.ndarray, quality: int = 72) -> bytes:
    ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("Failed to encode JPEG frame")
    return bytes(buf.tobytes())


@dataclass
class FrameItem:
    camera_id: str
    frame_bgr: np.ndarray
    received_s: float


class CameraFrameQueues:
    """
    Bounded per-camera processing queues (drop-oldest when depth > max_queue_depth)
    plus a short rolling ring buffer of recent decoded frames for multi-frame face scans.
    """

    def __init__(self, max_queue_depth: int = 2, history_len: int = 8) -> None:
        self.max_queue_depth = max(1, max_queue_depth)
        self.history_len = max(1, history_len)
        self._lock = threading.Lock()
        self._pending: dict[str, deque[FrameItem]] = {}
        self._history: dict[str, deque[FrameItem]] = {}
        self.dropped_count: int = 0

    def push(self, item: FrameItem) -> None:
        with self._lock:
            q = self._pending.get(item.camera_id)
            if q is None:
                q = deque()
                self._pending[item.camera_id] = q
            while len(q) >= self.max_queue_depth:
                q.popleft()
                self.dropped_count += 1
            q.append(item)

            hist = self._history.get(item.camera_id)
            if hist is None:
                hist = deque(maxlen=self.history_len)
                self._history[item.camera_id] = hist
            hist.append(item)

    def pop_latest(self, camera_id: str) -> FrameItem | None:
        with self._lock:
            q = self._pending.get(camera_id)
            if not q:
                return None
            # Drain to freshest frame if multiple accumulated
            item = q.pop()
            self.dropped_count += len(q)
            q.clear()
            return item

    def get_recent_frames(self, camera_id: str, count: int = 5) -> list[np.ndarray]:
        with self._lock:
            hist = self._history.get(camera_id)
            if not hist:
                return []
            items = list(hist)[-count:]
            return [i.frame_bgr for i in items]

    def total_pending_depth(self) -> int:
        with self._lock:
            return sum(len(q) for q in self._pending.values())
