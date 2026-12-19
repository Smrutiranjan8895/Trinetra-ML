"""Download and export open-source ONNX models (SCRFD, ArcFace, YOLOv8n, OSNet/MiniFASNet info)."""

from __future__ import annotations

import argparse
import io
import urllib.request
import zipfile
from pathlib import Path

BUFFALO_SC_URL = (
    "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_sc.zip"
)


def download_bytes(url: str) -> bytes:
    print(f"[download] Fetching {url} ...")
    req = urllib.request.Request(url, headers={"User-Agent": "Trinetra-ML/0.1"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        return resp.read()


def main() -> None:
    parser = argparse.ArgumentParser(description="Download/export ONNX models for Trinetra-ML")
    parser.add_argument("--out-dir", default="models", help="Target directory for ONNX models")
    parser.add_argument(
        "--export-yolo",
        action="store_true",
        help="Export yolov8n.onnx using ultralytics if installed",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. InsightFace buffalo_sc (det_500m.onnx + w600k_mbf.onnx)
    det_path = out_dir / "det_500m.onnx"
    rec_path = out_dir / "w600k_mbf.onnx"
    if not (det_path.exists() and rec_path.exists()):
        zip_bytes = download_bytes(BUFFALO_SC_URL)
        with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
            for member in zf.namelist():
                if member.endswith("det_500m.onnx"):
                    det_path.write_bytes(zf.read(member))
                    print(f"[ok] Saved {det_path}")
                elif member.endswith("w600k_mbf.onnx"):
                    rec_path.write_bytes(zf.read(member))
                    print(f"[ok] Saved {rec_path}")
    else:
        print("[skip] SCRFD + ArcFace ONNX models already present")

    # 2. YOLOv8n ONNX export (if ultralytics is available)
    yolo_path = out_dir / "yolov8n.onnx"
    if args.export_yolo and not yolo_path.exists():
        try:
            from ultralytics import YOLO  # type: ignore[import-not-found]

            model = YOLO("yolov8n.pt")
            exported = Path(model.export(format="onnx", imgsz=640, simplify=True))
            exported.replace(yolo_path)
            print(f"[ok] Exported {yolo_path}")
        except Exception as exc:
            print(f"[warn] YOLOv8n export skipped ({exc})")

    print(
        "[info] Optional ONNX models: "
        f"{out_dir / 'minifasnet_v2.onnx'} (liveness) and "
        f"{out_dir / 'osnet_x0_25.onnx'} (Re-ID). Fallbacks remain active if absent."
    )


if __name__ == "__main__":
    main()
