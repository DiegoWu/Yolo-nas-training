"""Download a dataset from Roboflow Universe in YOLOv8 format.

Requires:
    pip install roboflow

Usage:
    export ROBOFLOW_API_KEY=<your key>
    python scripts/download_dataset.py \
        --workspace basketball-6vyfz \
        --project   basketball-detection-srfkd \
        --version   1 \
        --output    data
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--workspace", required=True)
    p.add_argument("--project", required=True)
    p.add_argument("--version", required=True, type=int)
    p.add_argument("--output", default="data",
                   help="Where to place the downloaded dataset.")
    p.add_argument("--format", default="yolov8",
                   help="Roboflow export format (default: yolov8).")
    p.add_argument("--api-key", default=os.environ.get("ROBOFLOW_API_KEY"),
                   help="Roboflow API key (or set ROBOFLOW_API_KEY).")
    return p.parse_args()


def main() -> int:
    args = parse_args()

    if not args.api_key:
        print(
            "Missing Roboflow API key. Set ROBOFLOW_API_KEY or pass --api-key.",
            file=sys.stderr,
        )
        return 2

    try:
        from roboflow import Roboflow
    except ImportError:
        print("Missing dependency `roboflow`. Install with: pip install roboflow",
              file=sys.stderr)
        return 2

    output_root = Path(args.output)
    output_root.mkdir(parents=True, exist_ok=True)

    rf = Roboflow(api_key=args.api_key)
    project = rf.workspace(args.workspace).project(args.project)
    version = project.version(args.version)

    cwd = os.getcwd()
    os.chdir(output_root)
    try:
        dataset = version.download(args.format)
    finally:
        os.chdir(cwd)

    print(f"Dataset downloaded to: {Path(output_root) / Path(dataset.location).name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
