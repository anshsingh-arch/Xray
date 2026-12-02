"""CLI script to run the pretrained chest X-ray inference pipeline on a local image."""

from __future__ import annotations

import argparse
from pathlib import Path

from backend.app.services.imaging.pipeline import analyze_xray_bytes


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run TorchXRayVision densenet121-res224-all inference on an adult frontal chest X-ray."
    )
    parser.add_argument("image_path", type=Path, help="Path to .dcm, .png, .jpg, or .jpeg file")
    args = parser.parse_args()

    data = args.image_path.read_bytes()
    result = analyze_xray_bytes(data=data, filename=args.image_path.name)
    print(result.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
