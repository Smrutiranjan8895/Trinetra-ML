"""Startup-validated configuration for the Trinetra ML worker."""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Literal

from pydantic import BaseModel, Field, model_validator


class MlConfig(BaseModel):
    """Configuration validated at startup per TRD §17."""

    vz_worker_ws_url: str = Field(default="ws://localhost:4000/ws/worker", min_length=5)
    ml_worker_secret: str = Field(min_length=16)
    ml_device: Literal["cpu", "cuda"] = "cpu"
    t_assoc: float = Field(default=0.60, ge=0.0, le=1.0)
    t_margin: float = Field(default=0.05, ge=0.0, le=1.0)
    t_gap_max_s: int = Field(default=120, ge=1)
    rolling_window: int = Field(default=10, ge=1, le=60)
    min_crop_height: int = Field(default=96, ge=32)
    reid_frame_stride: int = Field(default=4, ge=1, le=30)
    max_queue_depth: int = Field(default=2, ge=1, le=10)
    heartbeat_interval_s: int = Field(default=5, ge=1, le=30)

    @model_validator(mode="after")
    def validate_ws_scheme(self) -> MlConfig:
        if not (
            self.vz_worker_ws_url.startswith("ws://")
            or self.vz_worker_ws_url.startswith("wss://")
        ):
            raise ValueError("vz_worker_ws_url must start with ws:// or wss://")
        return self


def load_config(environ: Mapping[str, str] | None = None) -> MlConfig:
    """Parse and validate ML configuration from environment variables."""
    env = os.environ if environ is None else environ
    return MlConfig(
        vz_worker_ws_url=env.get("VZ_WORKER_WS_URL", "ws://localhost:4000/ws/worker"),
        ml_worker_secret=env.get("ML_WORKER_SECRET", ""),
        ml_device=env.get("ML_DEVICE", "cpu"),  # type: ignore[arg-type]
        t_assoc=float(env.get("T_ASSOC", "0.60")),
        t_margin=float(env.get("T_MARGIN", "0.05")),
        t_gap_max_s=int(env.get("T_GAP_MAX_S", "120")),
        rolling_window=int(env.get("ROLLING_WINDOW", "10")),
        min_crop_height=int(env.get("MIN_CROP_HEIGHT", "96")),
        reid_frame_stride=int(env.get("REID_FRAME_STRIDE", "4")),
        max_queue_depth=int(env.get("MAX_QUEUE_DEPTH", "2")),
        heartbeat_interval_s=int(env.get("HEARTBEAT_INTERVAL_S", "5")),
    )
