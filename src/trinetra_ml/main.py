"""Entrypoint for running the Trinetra ML inference worker."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from trinetra_ml.config import load_config
from trinetra_ml.worker import TrinetraMlWorker


def _start_health_server(port: int, device: str, ws_url: str) -> None:
    """Serve GET /health for cloud hosts (Hugging Face Spaces / Render / Oracle containers)."""

    class HealthHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            if self.path not in ("/", "/health"):
                self.send_response(404)
                self.end_headers()
                return
            body = json.dumps(
                {
                    "status": "ok",
                    "service": "trinetra-ml",
                    "device": device,
                    "target_ws": ws_url,
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            return

    server = HTTPServer(("0.0.0.0", port), HealthHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    logging.info("ML health probe server listening on :%d", port)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    config = load_config()
    models_dir = Path(os.environ.get("TRINETRA_MODELS_DIR", "models"))

    if os.environ.get("ENABLE_HEALTH_SERVER") == "1" or "PORT" in os.environ:
        port = int(os.environ.get("PORT", "7860"))
        _start_health_server(port, config.ml_device, config.vz_worker_ws_url)

    worker = TrinetraMlWorker(config=config, models_dir=models_dir)
    try:
        asyncio.run(worker.run_forever())
    except KeyboardInterrupt:
        logging.info("Trinetra ML worker stopped.")


if __name__ == "__main__":
    main()
