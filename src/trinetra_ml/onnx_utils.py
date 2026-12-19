"""Unified ONNX session loader supporting onnxruntime (CPU/CUDA) with OpenCV DNN fallback."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class OnnxRunner:
    """Thin wrapper over onnxruntime.InferenceSession or cv2.dnn.Net."""

    def __init__(self, model_path: str | Path, device: str = "cpu") -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"ONNX model not found: {self.model_path}")

        self.backend = "none"
        self._ort_session: Any = None
        self._cv_net: Any = None
        self.input_name: str = "input.1"
        self.output_names: list[str] = []

        try:
            import onnxruntime as ort  # type: ignore[import-not-found]

            providers = (
                ["CUDAExecutionProvider", "CPUExecutionProvider"]
                if device == "cuda"
                else ["CPUExecutionProvider"]
            )
            self._ort_session = ort.InferenceSession(str(self.model_path), providers=providers)
            self.input_name = self._ort_session.get_inputs()[0].name
            self.output_names = [o.name for o in self._ort_session.get_outputs()]
            self.backend = "onnxruntime"
            logger.info("Loaded %s via onnxruntime (%s)", self.model_path.name, providers[0])
        except ImportError:
            self._cv_net = cv2.dnn.readNetFromONNX(str(self.model_path))
            if device == "cuda":
                try:
                    self._cv_net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
                    self._cv_net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)
                except Exception:
                    pass
            self.output_names = list(self._cv_net.getUnconnectedOutLayersNames())
            self.backend = "opencv-dnn"
            logger.warning(
                "onnxruntime not installed; loaded %s via OpenCV DNN fallback",
                self.model_path.name,
            )

    def run(self, input_tensor: np.ndarray) -> list[np.ndarray]:
        """Execute forward pass on an NCHW float32 tensor."""
        if self.backend == "onnxruntime":
            outputs = self._ort_session.run(self.output_names, {self.input_name: input_tensor})
            return [np.asarray(o) for o in outputs]

        self._cv_net.setInput(input_tensor)
        outs = self._cv_net.forward(self.output_names)
        if isinstance(outs, np.ndarray):
            return [outs]
        return [np.asarray(o) for o in outs]
