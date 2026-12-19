"""Entrypoint for running the Trinetra ML inference worker."""

from __future__ import annotations

import asyncio
import logging
import os
from pathlib import Path

from trinetra_ml.config import load_config
from trinetra_ml.worker import TrinetraMlWorker


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    config = load_config()
    models_dir = Path(os.environ.get("TRINETRA_MODELS_DIR", "models"))
    worker = TrinetraMlWorker(config=config, models_dir=models_dir)
    try:
        asyncio.run(worker.run_forever())
    except KeyboardInterrupt:
        logging.info("Trinetra ML worker stopped.")


if __name__ == "__main__":
    main()
