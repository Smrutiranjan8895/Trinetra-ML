"""Download open-source ONNX models (SCRFD, ArcFace MobileFaceNet, MiniFASNet) into models/."""

from __future__ import annotations

import argparse
import io
import urllib.request
import zipfile
from pathlib import Path

BUFFALO_SC_URL = (
    "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_sc.zip"
)
MINIFASNET_V2_URL = (
    "https://github.com/minivision-ai/Silent-Face-Anti-Spoofing/raw/master/"
    "resources/anti_spoof_models/2.7_80x80_MiniFASNetV2.onnx"
)


def download_bytes(url: str) -> bytes:
    print(f"[download] Fetching {url} ...")
    req = urllib.request.Request(url, headers={"User-Agent": "Trinetra-ML/0.1"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        return resp.read()


def main() -> None:
    parser = argparse.ArgumentParser(description="Download ONNX models for Trinetra-ML")
    parser.add_argument("--out-dir", default="models", help="Target directory for ONNX models")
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

    # 2. MiniFASNetV2 ONNX (note: Silent-Face repo stores .pth; ONNX export or converted file optional)
    print(
        "[info] For MiniFASNet ONNX anti-spoof, place exported 80x80 ONNX at "
        f"{out_dir / 'minifasnet_v2.onnx'} (heuristic liveness fallback active if absent)."
    )


if __name__ == "__main__":
    main()
