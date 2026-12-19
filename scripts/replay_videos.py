"""
Replay 2-3 multi-camera .mp4 files directly through the Trinetra ML Worker
without requiring live volunteers or physical cameras.

Example:
  python scripts/replay_videos.py --map cam-entry=entry.mp4 --map cam-face=face.mp4 --fps 4
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
from pathlib import Path

import cv2

from trinetra_ml.config import load_config
from trinetra_ml.worker import TrinetraMlWorker


async def feed_videos(
    worker: TrinetraMlWorker,
    mappings: list[tuple[str, Path]],
    fps: float,
    loop: bool,
) -> None:
    caps: dict[str, cv2.VideoCapture] = {}
    for cam_id, video_path in mappings:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video file: {video_path}")
        caps[cam_id] = cap

    interval = 1.0 / max(0.5, fps)
    try:
        while caps:
            for cam_id in list(caps.keys()):
                cap = caps[cam_id]
                ok, frame = cap.read()
                if not ok:
                    if loop:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        ok, frame = cap.read()
                    if not ok:
                        cap.release()
                        del caps[cam_id]
                        continue
                worker.push_decoded_frame(cam_id, frame)
            await asyncio.sleep(interval)
    finally:
        for cap in caps.values():
            cap.release()


async def run_replay(mappings: list[tuple[str, Path]], fps: float, loop: bool) -> None:
    cfg = load_config()
    models_dir = Path(os.environ.get("TRINETRA_MODELS_DIR", "models"))
    worker = TrinetraMlWorker(config=cfg, models_dir=models_dir)
    await asyncio.gather(
        worker.run_forever(),
        feed_videos(worker, mappings, fps=fps, loop=loop),
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(description="Multi-camera .mp4 replay feeder for Trinetra-ML")
    parser.add_argument(
        "--map",
        action="append",
        required=True,
        help="Camera-to-video mapping formatted as camera_id=/path/to/video.mp4",
    )
    parser.add_argument("--fps", type=float, default=4.0, help="Replay frame rate per camera")
    parser.add_argument("--loop", action="store_true", help="Loop videos continuously")
    args = parser.parse_args()

    parsed_mappings: list[tuple[str, Path]] = []
    for item in args.map:
        if "=" not in item:
            raise SystemExit(f"Invalid --map '{item}'; expected camera_id=path.mp4")
        cam_id, raw_path = item.split("=", 1)
        parsed_mappings.append((cam_id.strip(), Path(raw_path.strip())))

    try:
        asyncio.run(run_replay(parsed_mappings, fps=args.fps, loop=args.loop))
    except KeyboardInterrupt:
        print("Replay stopped.")


if __name__ == "__main__":
    main()
